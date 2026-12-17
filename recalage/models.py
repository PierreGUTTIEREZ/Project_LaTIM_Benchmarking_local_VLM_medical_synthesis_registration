"""Inventaire en lecture seule d'Ollama et préparation du checkpoint Tencent.

Ne réalise aucune inférence et ne charge aucun modèle sur le GPU.
"""

import argparse
import importlib.metadata
import json
import urllib.request
from pathlib import Path

from common import config, sha256, write_json
from judges import api


def prepare(out, download=False):
    tags = {item["name"]: item for item in api("tags")["models"]}
    records = {}
    for name in config()["models"]:
        if name.startswith("tencent/"):
            with urllib.request.urlopen("https://huggingface.co/api/models/" + name) as response:
                metadata = json.load(response)
            record = {
                "engine": "transformers",
                "revision": metadata["sha"],
                "model": name,
                "dtype": "bfloat16",
                "quantization": "none",
                "mode": "experimental text generation; no pixel decoder",
                "snapshot": None,
            }
            if download:
                from huggingface_hub import snapshot_download

                snapshot = Path(snapshot_download(name, revision=metadata["sha"]))
                record["snapshot"] = str(snapshot)
                record["files_sha256"] = {
                    p.name: sha256(p) for p in snapshot.iterdir() if p.is_file()
                }
            records[name] = record
        elif name not in tags:
            records[name] = {"engine": "ollama", "status": "not_installed"}
        else:
            details = api("show", {"model": name})
            records[name] = {
                "engine": "ollama",
                "digest": tags[name]["digest"],
                "details": tags[name]["details"],
                "capabilities": details.get("capabilities"),
                "parameters": details.get("parameters"),
                "model_info": details.get("model_info"),
                "template": details.get("template"),
            }
    packages = ["torch", "torchvision", "transformers", "numpy", "SimpleITK", "itk-elastix"]
    result = {
        "ollama_version": api("version"),
        "models": records,
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }
    write_json(out, result)
    print("Métadonnées figées : " + ", ".join(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download-tencent", action="store_true")
    args = parser.parse_args()
    prepare(args.out, args.download_tencent)
