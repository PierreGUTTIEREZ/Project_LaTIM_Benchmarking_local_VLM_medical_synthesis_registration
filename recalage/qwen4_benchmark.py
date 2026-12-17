"""Rejeu exhaustif des entrées pTVreg avec Qwen4, dans un dossier de campagne dédié."""

import argparse
import contextlib
import json
import os
import socket
import subprocess
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

from common import bind_run, digest, read_json, sha256, write_json
from embedding_benchmark import output_lock
from final_engine import (
    MEDIA_MARKER,
    PROBES,
    SEED,
    encode_files,
    fixture,
    payload,
    render_probe,
    request,
    validate,
)
from gpu import check_deadline, gpu_session

MODEL = "qwen4"
ALIAS = "Qwen4-35B-A3B-Q6_K"
MODES = ("off", "low", "high", "xhigh")
CONTEXT = 49152
BUDGETS = dict(off=(2048, 4096, 8192), low=(4096, 8192, 16384, 32768),
               high=(8192, 16384, 24576, 32768), xhigh=(16384, 24576, 32768))
PROJECT = Path(os.getenv("LATIM_PROJECT_DIR", Path.home() / "projets/groupe32")).expanduser()
SOURCE = PROJECT / "runs/benchmark-ptvreg-20261126"
DEFAULT_SOURCES = tuple(SOURCE / f"{fmt}-orientation-v2/manifest-placement-strong.json"
                       for fmt in ("mosaic3", "series16"))
DEFAULT_MODEL = PROJECT / "models/qwen4-35b-a3b-q6"
DEFAULT_OUTPUT = PROJECT / "runs/qwen4-ptvreg-20261204"


def build_catalog(sources):
    rows = {}
    manifests = []
    for path in sources:
        info = read_json(path)
        manifests.append(dict(path=str(path.resolve()), sha256=sha256(path), common=info["common"]))
        for r in info["rows"]:
            previous = rows.get(r["id"])
            if previous:
                # The two original renders deduplicate by input identity.
                def base(x):
                    return {k: v for k, v in x.items() if k not in ("blocks", "files")}
                def visual(x):
                    return [(f["sha256"], f["size"]) for f in x["files"]]
                if base(r) != base(previous) or visual(r) != visual(previous):
                    raise ValueError(f"Un identifiant désigne deux requêtes {r['id']}")
                previous["blocks"] = sorted(set(previous["blocks"]) | set(r["blocks"]))
                continue
            files = [dict(f, file=str((path.parent / f["file"]).resolve(strict=True))) for f in r["files"]]
            rows[r["id"]] = dict(r, files=files)
    if not rows:
        raise ValueError("Aucune requête dans les manifestes")
    return dict(rows=list(rows.values()), sources=manifests, patients=sorted({r["case"] for r in rows.values()}))


def installation(directory):
    note = read_json(directory / "installation.json")
    server, _ = runtime(directory)
    weight = directory / "Qwen4-35B-A3B-Q6_K.gguf"
    projection = directory / "mmproj-Qwen4-35B-A3B-BF16.gguf"
    for p in (weight, projection):
        if p.stat().st_size != note["files"][p.name]["bytes"]:
            raise ValueError(f"Poids incomplets {p}")
    return dict(alias=ALIAS, quant="Q6_K", engine="llama.cpp", version=note["runtime"],
                revision=note["revision"], modes=list(MODES), seed=SEED, n_ctx=CONTEXT,
                files=note["files"], binary_sha256=sha256(server))


def runtime(directory):
    native = directory / "runtime/b12973-cuda12.8"
    binary = native / "llama-b12973/llama-server"
    cuda = native / "cudart-llama-b12973-bin-ubuntu-cuda-12.8-x64"
    return binary, f"{binary.parent}:{cuda}"


def request_body(mode, row, images, budget):
    body = payload(MODEL, {"alias": ALIAS}, mode, row, images)
    body.update(max_tokens=budget, chat_template_kwargs={"reasoning_effort": mode, "enable_thinking": mode != "off"})
    return body


@contextlib.contextmanager
def dedicated_server(directory, log_path, check, *, cpu=False):
    binary, libraries = runtime(directory)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [str(binary), "--model", str(directory / "Qwen4-35B-A3B-Q6_K.gguf"),
           "--mmproj", str(directory / "mmproj-Qwen4-35B-A3B-BF16.gguf"),
           "--host", "127.0.0.1", "--port", str(port), "--alias", ALIAS, "--parallel", "1",
           "--ctx-size", "1024" if cpu else str(CONTEXT), "--load-mode", "mmap", "--lazy-mode", "on",
           "--jinja", "--reasoning-format", "deepseek", "--no-context-shift", "--no-webui", "--no-warmup"]
    env = {**os.environ, "LD_LIBRARY_PATH": libraries, "LLAMA_MEDIA_MARKER": MEDIA_MARKER}
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd += ["--device", "none", "--fit", "off", "--n-gpu-layers", "0", "--no-mmproj-offload",
                "--threads", "2", "--threads-batch", "2", "--batch-size", "64", "--ubatch-size", "64"]
    else:
        cmd += ["--n-gpu-layers", "auto", "--fit", "on", "--fit-target", "2048",
                "--flash-attn", "on", "--cache-type-k", "f16", "--cache-type-v", "f16",
                "--threads", "4", "--batch-size", "256", "--ubatch-size", "128"]
    with log_path.open("ab") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            started = time.monotonic()
            while proc.poll() is None and time.monotonic() - started < 500:
                check()
                try:
                    if request(url + "/health", timeout=2).get("status") == "ok":
                        break
                except (ValueError, URLError, TimeoutError):
                    pass
                time.sleep(2)
            else:
                raise RuntimeError(f"Qwen4 indisponible. Consulter {log_path}")
            yield dict(url=url, process=proc, load_seconds=time.monotonic()-started)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def decode_result(response, task, mode):
    choice = response["choices"][0]
    message = choice["message"]
    usage = response.get("usage", {})
    record = dict(finish=choice["finish_reason"], content=message.get("content"),
                  thinking=message.get("reasoning_content"), prompt_tokens=usage.get("prompt_tokens"),
                  output_tokens=usage.get("completion_tokens"), timings=response.get("timings"))
    if record["finish"] == "length":
        return dict(record, status="truncated")
    if record["finish"] != "stop":
        return dict(record, status="stop_error")
    if bool((record["thinking"] or "").strip()) != (mode != "off"):
        return dict(record, status="thinking_mismatch")
    try:
        return dict(record, status="ok", answer=validate(record["content"], task), effective_mode=mode)
    except (TypeError, ValueError):
        return dict(record, status="invalid_json")


def result_path(directory, row, mode):
    key = digest([row["id"], mode])
    return directory / "records" / key[:2] / f"{key}.json"


def run_request(endpoint, directory, row, mode, check, transport=request):
    path = result_path(directory, row, mode)
    record = read_json(path) if path.exists() else dict(
        id=path.stem, input=row["id"], model=MODEL, requested_mode=mode, effective_mode=None, attempts=[])
    if "status" in record:
        return record
    budgets = BUDGETS[mode]
    images = encode_files(directory, row)
    for budget in budgets[len(record["attempts"]):]:
        timeout = check()
        start = time.monotonic()
        url = endpoint["url"] + "/v1/chat/completions"
        try:
            response = transport(url, request_body(mode, row, images, budget), timeout=timeout)
        except ValueError as exc:
            if str(exc).startswith(("HTTP 5","HTTP 429")):
                raise RuntimeError("Le serveur a interrompu l’inférence. Reprendre la même campagne.") from exc
            record.update(status="request_error", error=str(exc), created_at=datetime.now(timezone.utc).isoformat())
            write_json(path, record)
            return record
        outcome = decode_result(response, row["task"], mode)
        record["attempts"].append(dict(
            max_tokens=budget, wall_seconds=time.monotonic()-start,
            **{k:outcome.get(k) for k in ("finish","status","prompt_tokens","output_tokens")}))
        if outcome["status"] != "truncated" or budget == budgets[-1]:
            record.update(outcome, wall_seconds=sum(a["wall_seconds"] for a in record["attempts"]),
                          created_at=datetime.now(timezone.utc).isoformat())
        write_json(path, record)
        if "status" in record:
            return record
    raise ValueError(f"Journal incomplet {path}")


def plan_data(catalog):
    rows = catalog["rows"]
    return dict(inputs=len(rows), planned_requests=len(rows)*len(MODES), modes=list(MODES),
                by_task=dict(Counter(r["task"] for r in rows)),
                by_partition=dict(Counter(r["partition"] for r in rows)),
                by_layout=dict(Counter(r["layout"] for r in rows)),
                by_file_count=dict(Counter(len(r["files"]) for r in rows)),
                blocks=sorted({b for r in rows for b in r["blocks"]}), patients=catalog["patients"])


def test_cpu(directory, output):
    templates = {}
    with dedicated_server(directory, output/"cpu-server.log", lambda: None, cpu=True) as endpoint:
        for kind, (count, width) in PROBES.items():
            images, _ = fixture(count, width)
            labels = ([f"SLICE {i} {role}" for i in range(1,17) for role in ("FIXED","REGISTERED")]
                      if kind=="pairs32" else [f"SLICE {i}" for i in range(1,count+1)])
            for mode in MODES:
                row = dict(task="alignment", labels=labels, prompt="Return the requested JSON.")
                templates[kind,mode] = render_probe(MODEL,endpoint,request_body(mode,row,images,64),labels)["sha256"]
            if len({templates[kind,mode] for mode in MODES}) != len(MODES):
                raise ValueError(f"Les modes de raisonnement ne sont pas distingués pour {kind}")
        images, _ = fixture(1,512)
        row = dict(task="plausibility", labels=[], prompt='Score 100 for blue, 0 for red. Write a short reason and set defect to "no".')
        response = request(endpoint["url"]+"/v1/chat/completions",request_body("off",row,images,128),timeout=180)
        result = decode_result(response,row["task"],"off")
        if result["status"]!="ok" or result["answer"]["score"]!=100:
            raise ValueError("Échec du témoin vision et JSON sur CPU")
    return dict(templates={f"{kind}/{mode}":sha for (kind,mode),sha in templates.items()}, vision_json=result)


def make_report(output, catalog):
    from final_reports import report
    records, coverage = {}, defaultdict(Counter)
    m = read_json(output/"run.json")["model"]
    # These are the same assets used by the vision-only adapter.
    weight, projection = ("Qwen4-35B-A3B-Q6_K.gguf","mmproj-Qwen4-35B-A3B-BF16.gguf")
    inventory={MODEL:dict(m,weight=weight,projection=projection,
                          manifest=dict(files=[dict(name=k, **v) for k,v in m["files"].items()]))}
    for row in catalog["rows"]:
        for mode in MODES:
            path = result_path(output,row,mode)
            record = read_json(path) if path.is_file() else {}
            coverage[row["partition"]][record.get("status","pending")] += 1
            if "status" in record:
                records[row["id"],mode] = record
    for source in catalog["sources"]:
        manifest=Path(source["path"])
        if sha256(manifest) != source["sha256"]:
            raise ValueError(f"Le manifeste source a changé {manifest}")
        source_rows=read_json(manifest)["rows"]
        for part in coverage:
            # The original reports compare paired arms within one common format.
            reports = output/"rapport"/source["common"]/part
            reports.mkdir(parents=True,exist_ok=True)
            write_json(reports/"run.json",dict(partition=part, blocks=None, inventory=inventory,
                                             manifest_sha256=source["sha256"]))
            temp = reports/"qwen4.jsonl.tmp"
            with temp.open("w",encoding="utf-8") as handle:
                for row in source_rows:
                    if row["partition"] != part:
                        continue
                    for mode in MODES:
                        if record := records.get((row["id"],mode)):
                            handle.write(json.dumps(record,ensure_ascii=False)+"\n")
            temp.replace(reports/"qwen4.jsonl")
            report(manifest, reports, reports, model_modes={MODEL:MODES})
    write_json(output/"rapport/couverture.json", coverage)
    return coverage


def scheduled_requests(rows):
    """Teste tôt des requêtes de chaque format, en commençant par les pilotes."""
    for part in ("pilot","exploratory"):
        groups = defaultdict(deque)
        for row in rows:
            if row["partition"] == part:
                for mode in MODES:
                    key = (len(row["files"]),tuple(row["files"][0]["size"]),bool(row["labels"]),mode)
                    groups[key].append((row,mode))
        while groups:
            for key, items in list(groups.items()):
                yield items.popleft()
                if not items:
                    del groups[key]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare","plan","test-cpu","run","report"))
    cli.add_argument("--sources", nargs="+", type=Path, default=DEFAULT_SOURCES)
    cli.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--reservation", type=Path)
    cli.add_argument("--partition", choices=("pilot","exploratory"))
    cli.add_argument("--limit", type=int)
    args = cli.parse_args(argv)
    if args.action=="run" and not args.reservation:
        cli.error("--reservation est requis pour run")
    if args.limit is not None and args.limit<1:
        cli.error("--limit doit être positif")
    os.umask(0o077)
    with output_lock(args.output):
        manifest = args.output/"manifest.json"
        if args.action=="prepare" or not manifest.is_file():
            catalog=build_catalog(args.sources)
            if manifest.exists() and read_json(manifest)!=catalog:
                raise ValueError("Ce dossier de campagne contient déjà un autre manifeste")
            write_json(manifest,catalog)
        catalog=read_json(manifest)
        models=installation(args.model_dir)
        bind_run(args.output,dict(model=models, manifest_sha256=sha256(manifest), budgets=BUDGETS))
        summary=plan_data(catalog)
        if args.action=="test-cpu":
            check=test_cpu(args.model_dir,args.output)
            write_json(args.output/"cpu-readiness.json",check)
            summary["cpu_templates"]=len(check["templates"])
        elif args.action=="run":
            selected=[r for r in catalog["rows"] if args.partition is None or r["partition"]==args.partition]
            tasks=[]
            for row,mode in scheduled_requests(selected):
                path=result_path(args.output,row,mode)
                if not path.exists() or "status" not in read_json(path):
                    tasks.append((row,mode))
            tasks=tasks[:args.limit]
            if tasks:
                with gpu_session(args.reservation,scope="final") as end:
                    def check():
                        check_deadline(end)
                        return 7200 if end is None else min(7200,((end-datetime.now(timezone.utc)).total_seconds()-300))
                    with dedicated_server(args.model_dir,args.output/"server.log",check) as endpoint:
                        for i,(row,mode) in enumerate(tasks,1):
                            rec=run_request(endpoint,args.output,row,mode,check)
                            print(f"{i}/{len(tasks)} · {row['partition']} · {mode} · {rec['status']}",flush=True)
            summary["reports"]=make_report(args.output,catalog)
        elif args.action=="report":
            summary["reports"]=make_report(args.output,catalog)
        print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
