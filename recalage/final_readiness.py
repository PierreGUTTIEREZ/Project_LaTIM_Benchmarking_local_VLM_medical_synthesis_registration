"""CPU checks of the complete campaign manifest and its largest requests."""

import json
from collections import Counter, defaultdict

from PIL import Image

from common import read_json, sha256, write_json
from final_engine import MODELS, PROBES, encode_files, payload, required_probe
from final_manifest import RENDER_VERSION


def verify_manifest(manifest, output):
    doc = read_json(manifest)
    rows = doc["rows"]
    if doc.get("render_version") != RENDER_VERSION or not doc.get("placement"):
        raise ValueError("Expected the corrected orientation and paired placement manifest")
    if (
        len({r["id"] for r in rows}) != len(rows)
        or set(doc["patients"]) != set(range(1, 11))
        or len([r for r in rows if "core" in r["blocks"]]) != 200
    ):
        raise ValueError("Incomplete or duplicate input rows")
    files, counts, largest = {}, Counter(), {}
    arms = defaultdict(set)
    for row in rows:
        images = row["files"]
        kind = required_probe(row)
        count, width = PROBES[kind]
        if len(images) != count or any(f["size"] != [width, 512] for f in images):
            raise ValueError(f"Incorrect visual dimensions: {row['id']}")
        if kind == "pairs32":
            labels = [f"SLICE {i} {role}" for i in range(1, 17) for role in ("FIXED", "REGISTERED")]
            if row["labels"] != labels:
                raise ValueError("Wrong fixed/registered order")
        if (
            row["case"] == 10
            and row["variant"] != "extreme"
            and not all(ref.get("lung_reference_mask_sha256") for ref in row["reference"])
        ):
            raise ValueError("Case 10 must use the corrected reference")
        counts[kind] += 1
        if "placement" in row["blocks"]:
            arms[row["case"], row["orientation"], row["task"], row["variant"]].add(row["placement"])
        for f in images:
            if f["file"] not in files:
                path = manifest.parent / f["file"]
                if sha256(path) != f["sha256"]:
                    raise ValueError(f"PNG has changed: {path}")
                with Image.open(path) as image:
                    if list(image.size) != f["size"] or image.mode != "RGB":
                        raise ValueError(f"Incorrect PNG geometry or encoding: {path}")
                files[f["file"]] = (f["sha256"], f["size"], path.stat().st_size)
            if files[f["file"]][:2] != (f["sha256"], f["size"]):
                raise ValueError("Inconsistent metadata for repeated PNG")
        if kind in ("pairs32", "series32", "wide16"):
            size = sum(files[f["file"]][2] for f in images)
            if size > largest.get(kind, (0, None))[0]:
                largest[kind] = size, row
    if len(arms) != 200 or any(v != {"full_volume", "lung_mask"} for v in arms.values()):
        raise ValueError("Incomplete placement comparison")
    payload_sizes = {}
    for kind, (_, row) in largest.items():
        encoded = encode_files(manifest.parent, row)
        payload_sizes[kind] = {
            key: len(
                json.dumps(payload(key, {"alias": MODELS[key][0]}, mode, row, encoded)).encode()
            )
            for key, mode in (("qwen", "off"), ("gemma", "off"))
        }
    configurations = sum(len(modes) for _, _, modes in MODELS.values())
    summary = dict(
        manifest_sha256=sha256(manifest),
        common=doc["common"],
        rows=len(rows),
        png_verified=len(files),
        counts_by_probe=counts,
        placement_pairs=len(arms),
        configurations=configurations,
        maximum_requests=len(rows) * configurations,
        requests_by_partition={
            k: n * configurations for k, n in Counter(r["partition"] for r in rows).items()
        },
        largest_request_bytes_on_wire=payload_sizes,
    )
    write_json(output, summary)
    return summary
