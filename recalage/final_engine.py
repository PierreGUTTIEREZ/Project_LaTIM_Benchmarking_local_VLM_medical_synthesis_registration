"""Serial inference on the station, capability probes and append-only results."""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from common import digest, sha256, write_json

MODELS = {
    "qwen": ("qwen3.8:27b", "Q4_K_M", ("off", "low", "medium", "xhigh")),
    "gemma": ("gemma4-31b-q6", "Q6_K", ("off", "on")),
    "minicpm": ("minicpm-v47-35b-q6", "Q6_K", ("off", "on")),
    "nemotron": ("nemotron3-nano-omni-q5", "UD-Q5_K_S", ("off", "on")),
    "tencent": ("wemm-ecom-35b-q4", "Q4_K_M", ("off", "on")),
    "muse": ("muse-glimmer-30b-dynamic", "Q4_K_XL", ("low", "medium", "high", "xhigh")),
}
CONTEXT = 32768
OUTPUT = 8192
SEED = 32026
PORT = 18132
MEDIA_MARKER = "<<<G32_MEDIA_INPUT>>>"


class ModelUnavailable(RuntimeError):
    """The dedicated model server could not start or stopped responding."""


def request(url, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:2000]
        raise ValueError(f"HTTP {exc.code}: {detail}") from exc


def ollama(endpoint, body=None, timeout=300):
    return request(f"http://127.0.0.1:11434/api/{endpoint}", body, timeout)


def engine_inventory(cache):
    binary = cache / "runtime/llama-b12721/llama-server"
    cudart = (cache / "runtime-cudart.txt").read_text().strip()
    env = {**os.environ, "LD_LIBRARY_PATH": f"{binary.parent}:{cudart}"}
    version = subprocess.run(
        [str(binary), "--version"], check=True, env=env, capture_output=True, text=True
    )
    result = {}
    binary_digest = sha256(binary)
    for key, (name, quant, modes) in MODELS.items():
        row = dict(alias=name, quant=quant, modes=modes, n_ctx=CONTEXT, n_predict=OUTPUT, seed=SEED)
        if key == "qwen":
            info = ollama("show", {"model": name})
            if info["details"]["quantization_level"] != quant:
                raise ValueError(f"Ollama {name} quantization mismatch")
            if not {"vision", "thinking"}.issubset(info["capabilities"]):
                raise ValueError(f"Ollama {name} lacks expected capabilities")
            tags = ollama("tags")["models"]
            model_digest = next(item["digest"] for item in tags if item["name"] == name)
            row.update(
                engine="ollama",
                version=ollama("version")["version"],
                model_digest=model_digest,
                capabilities=info["capabilities"],
                template_sha256=digest(info["template"]),
            )
        else:
            manifest = json.loads((cache / name / "manifest.json").read_text())
            files = {item["name"]: item for item in manifest["files"]}
            for filename, item in files.items():
                if (cache / name / filename).stat().st_size != item["size"]:
                    raise ValueError(f"File size mismatch: {name}/{filename}")
            (weight,) = [
                f for f in files if f.lower().endswith(".gguf") and not f.startswith("mmproj")
            ]
            (projection,) = [f for f in files if f.startswith("mmproj")]
            row.update(
                engine="llama.cpp",
                version=version.stderr.strip() or version.stdout.strip(),
                binary_sha256=binary_digest,
                weight=weight,
                projection=projection,
                manifest=manifest,
                runtime=dict(batch=512, microbatch=128, gpu_layers="fit", port=PORT),
            )
            if key == "minicpm":
                row["template_sha256"] = sha256(cache / name / "thinking.jinja")
                row["template_source"] = json.loads(
                    (cache / name / "thinking-source.json").read_text()
                )
        result[key] = row
    return result


def gpu_state():
    if not shutil.which("nvidia-smi"):
        return None
    raw = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=8,
    )
    if raw.returncode:
        return None
    return [list(map(int, line.split(","))) for line in raw.stdout.splitlines() if line.strip()]


@contextmanager
def server(cache, key, config, log_path, cpu_only=False, startup_timeout=500):
    if config["engine"] == "ollama":
        if ollama("ps")["models"]:
            raise RuntimeError(
                "Ollama already has resident models; resolve the shared GPU state before running"
            )
        try:
            yield None
        finally:
            ollama("chat", {"model": config["alias"], "messages": [], "keep_alive": 0}, timeout=30)
        return
    if not cpu_only and ollama("ps")["models"]:
        raise RuntimeError("Resolve resident Ollama models before starting llama-server")
    port = PORT + 20 if cpu_only else PORT
    url = f"http://127.0.0.1:{port}"
    try:
        request(url + "/health", timeout=2)
    except URLError:
        pass
    else:
        raise RuntimeError(f"Port occupied: {port}")
    name = config["alias"]
    binary = cache / "runtime/llama-b12721/llama-server"
    cudart = (cache / "runtime-cudart.txt").read_text().strip()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": f"{binary.parent}:{cudart}",
        "LLAMA_MEDIA_MARKER": MEDIA_MARKER,
    }
    command = [
        str(binary),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        name,
        "--model",
        str(cache / name / config["weight"]),
        "--mmproj",
        str(cache / name / config["projection"]),
        "--ctx-size",
        str(1024 if cpu_only else CONTEXT),
        "--parallel",
        "1",
        "--jinja",
        "--batch-size",
        "512",
        "--ubatch-size",
        "128",
        "--reasoning-format",
        "deepseek",
    ]
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
        command += [
            "--fit",
            "off",
            "--n-gpu-layers",
            "0",
            "--no-mmproj-offload",
            "--no-warmup",
            "--threads",
            "2",
        ]
    else:
        command += ["--fit", "on"]
    if key == "minicpm":
        command.extend(["--chat-template-file", str(cache / name / "thinking.jinja")])
    started = time.monotonic()
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL
        )
        try:
            while time.monotonic() - started < startup_timeout and process.poll() is None:
                try:
                    health = request(url + "/health", timeout=3)
                    if health.get("status") == "ok":
                        break
                except (ValueError, URLError, TimeoutError):
                    pass
                time.sleep(2)
            else:
                if process.poll() is None and startup_timeout < 500:
                    raise RuntimeError(
                        f"Insufficient time left to start {key}; resume in the next slot"
                    )
                raise ModelUnavailable(f"{key} server failed to start; inspect {log_path}")
            props = request(url + "/props")
            yield {
                "url": url,
                "load_seconds": time.monotonic() - started,
                "template_sha256": digest(props.get("chat_template", "")),
                "props": props,
                "process": process,
            }
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def schema(task):
    choices = {"pairwise": ("choice", ["A", "B", "tie"])}
    props = {"reason": {"type": "string"}}
    if task in choices:
        key, values = choices[task]
        props[key] = dict(type="string", enum=values)
    elif task == "probe":
        props.update({k: dict(type="string", enum=["red", "blue"]) for k in ("first", "last")})
    else:
        props["score"] = dict(type="integer", minimum=0, maximum=100)
        if task == "plausibility":
            props["defect"] = dict(type="string", enum=["yes", "no", "uncertain"])
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


def validate(raw, task):
    value = json.loads(raw)
    definitions = schema(task)["properties"]
    if not isinstance(value, dict) or set(value) != set(definitions):
        raise ValueError("Unexpected JSON fields")
    for field, limit in definitions.items():
        given = value[field]
        if field == "score":
            if type(given) is not int or not 0 <= given <= 100:
                raise ValueError("Invalid score")
        elif type(given) is not str or (field == "reason" and not 0 < len(given.strip()) <= 500):
            raise ValueError(f"Invalid {field}")
        elif "enum" in limit and given not in limit["enum"]:
            raise ValueError(f"Invalid {field}")
    return value


def payload(key, config, mode, row, images):
    labels = row["labels"]
    prompt = row["prompt"]
    if labels and len(labels) != len(images):
        raise ValueError("Incorrect label count")
    if key == "qwen":
        prefix = "".join(f"[img]\n{label}\n" for label in labels)
        return dict(
            model=config["alias"],
            stream=False,
            format=schema(row["task"]),
            think=False if mode == "off" else mode,
            keep_alive="10m",
            options=dict(num_ctx=CONTEXT, num_predict=OUTPUT, temperature=0, seed=SEED),
            messages=[dict(role="user", content=prefix + prompt, images=images)],
        )
    content = []
    for i, img in enumerate(images):
        content.append(dict(type="image_url", image_url=dict(url="data:image/png;base64," + img)))
        if labels:
            content.append(dict(type="text", text=labels[i] + "\n"))
    content.append(dict(type="text", text=prompt))
    kwargs = (
        {"reasoning_strength": mode, "enable_thinking": True}
        if key == "muse"
        else {"enable_thinking": mode == "on"}
    )
    return dict(
        model=config["alias"],
        stream=False,
        max_tokens=OUTPUT,
        temperature=0,
        seed=SEED,
        cache_prompt=False,
        chat_template_kwargs=kwargs,
        messages=[dict(role="user", content=content)],
        response_format=dict(
            type="json_schema",
            json_schema=dict(name="verdict", strict=True, schema=schema(row["task"])),
        ),
    )


def render_probe(key, endpoint, body, labels):
    if key == "qwen":
        reply = ollama("chat", {**body, "_debug_render_only": True}, timeout=60)["_debug_info"]
        prompt = reply["rendered_template"]
        count = len(body["messages"][0]["images"])
        markers = list(map(int, re.findall(r"\[img-(\d+)\]", prompt)))
        if (
            reply["image_count"] != count
            or markers != list(range(count))
            or any(f"[img-{i}]\n{label}\n" not in prompt for i, label in enumerate(labels))
        ):
            raise ValueError("Ollama interleaving failed")
    else:
        reply = request(endpoint["url"] + "/apply-template", body, timeout=60)
        prompt = reply["prompt"]
        count = sum(x["type"] == "image_url" for x in body["messages"][0]["content"])
        pattern = r"SLICE \d+(?: FIXED| REGISTERED)?\b"
        offsets = [m.start() for m in re.finditer(pattern, prompt)]
        markers = [m.start() for m in re.finditer(re.escape(MEDIA_MARKER), prompt)]
        actual_labels = re.findall(pattern, prompt)
        if (
            actual_labels != labels
            or len(markers) != count
            or (
                labels
                and sorted(markers + offsets) != [v for pair in zip(markers, offsets) for v in pair]
            )
        ):
            raise ValueError("llama.cpp label ordering failed")
    return dict(sha256=digest(prompt), tail=prompt[-220:])


def infer(key, endpoint, body, timeout=900):
    started = time.monotonic()
    gpu_before = gpu_state()
    if key == "qwen":
        raw = ollama("chat", body, timeout=timeout)
        msg = raw["message"]
        out = dict(
            content=msg.get("content"),
            thinking=msg.get("thinking"),
            finish=raw.get("done_reason"),
            prompt_tokens=raw.get("prompt_eval_count"),
            output_tokens=raw.get("eval_count"),
            load_seconds=raw.get("load_duration", 0) / 1e9,
            timings={k: v for k, v in raw.items() if k.endswith("_duration")},
        )
    else:
        raw = request(endpoint["url"] + "/v1/chat/completions", body, timeout=timeout)
        choice = raw["choices"][0]
        msg, usage = choice["message"], raw.get("usage", {})
        out = dict(
            content=msg.get("content"),
            thinking=msg.get("reasoning_content"),
            finish=choice["finish_reason"],
            prompt_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            load_seconds=endpoint["load_seconds"],
            timings=raw.get("timings"),
            usage=usage,
        )
    return dict(
        **out, wall_seconds=time.monotonic() - started, gpu_before=gpu_before, gpu_after=gpu_state()
    )


def judge(key, endpoint, body, row, mode, timeout=900):
    out = infer(key, endpoint, body, timeout)
    out["effective_mode"] = None
    if out["finish"] == "length":
        out["status"] = "truncated"
        return out
    if (
        out["finish"] != "stop"
        or not out["prompt_tokens"]
        or out["prompt_tokens"] >= CONTEXT - OUTPUT
    ):
        out["status"] = "context_or_stop_error"
        return out
    thinking = bool((out["thinking"] or "").strip())
    if thinking != (mode != "off"):
        out["status"] = "thinking_mismatch"
        return out
    out["effective_mode"] = mode
    try:
        out["answer"] = validate(out["content"], row["task"])
        out["status"] = "ok"
    except (ValueError, TypeError) as exc:
        out.update(status="invalid_json", error=str(exc))
    return out


def fixture(count, width):
    array = []
    for i in range(count):
        color = ("red" if i % 2 == 0 else "blue") if count > 1 else "blue"
        stream = BytesIO()
        image = Image.new("RGB", (width, 512), color)
        image.paste("white", (i * 3, 4, i * 3 + 6, 12))  # Each file is distinct.
        image.save(stream, "PNG")
        array.append(base64.b64encode(stream.getvalue()).decode())
    return array, (
        "blue" if count == 1 else "red",
        "blue" if count == 1 or count % 2 == 0 else "red",
    )


PROBES = {
    "single": (1, 512),
    "mosaic": (1, 1536),
    "series8": (8, 512),
    "series16": (16, 512),
    "wide16": (16, 1024),
    "series32": (32, 512),
    "pairs32": (32, 512),
    "individual3": (3, 512),
}


def probe_model(cache, out, key, cfg, check):
    previous = qualification(out, key, cfg)
    rows = list(previous.values())
    timeout = check()
    with server(
        cache, key, cfg, out / f"{key}.server.log", startup_timeout=min(500, timeout or 500)
    ) as endpoint:
        for mode in cfg["modes"]:
            for name, (count, width) in PROBES.items():
                if (mode, name) in previous:
                    continue
                timeout = check()
                images, expected = fixture(count, width)
                labels = [f"SLICE {i + 1}" for i in range(count)] if name == "series16" else []
                if name == "pairs32":
                    labels = [
                        f"SLICE {i} {role}"
                        for i in range(1, 17)
                        for role in ("FIXED", "REGISTERED")
                    ]
                row = dict(
                    labels=labels,
                    task="probe",
                    prompt="Report the colors of the first and last images in order. "
                    "Return JSON with first and last (blue or red) and a short reason.",
                )
                record = dict(
                    model=key, mode=mode, name=name, count=count, width=width, expected=expected
                )
                try:
                    body = payload(key, cfg, mode, row, images)
                    record["template"] = render_probe(key, endpoint, body, labels)
                    with sample_vram() as samples:
                        record.update(judge(key, endpoint, body, row, mode, timeout=timeout or 900))
                    record["vram_peak_mib_sampled"] = max(samples, default=None)
                    if key == "qwen":
                        record["placement"] = [
                            {k: m.get(k) for k in ("name", "size", "size_vram", "context_length")}
                            for m in ollama("ps")["models"]
                        ]
                    if (
                        record["status"] == "ok"
                        and (record["answer"]["first"], record["answer"]["last"]) != expected
                    ):
                        record["status"] = "visual_probe_mismatch"
                except (ValueError, URLError, TimeoutError, KeyError) as exc:
                    record.update(status="request_error", error=str(exc))
                if record["status"] == "request_error" and "timed out" in record["error"].lower():
                    write_json(out / f"{key}.interrupted-probe.json", record)
                    raise RuntimeError("Qualification timeout; verify GPU state before resuming")
                rows.append(record)
                print(f"{key}/{mode}/{name}: {record['status']}", flush=True)
                write_json(out / f"{key}.qualification.json", dict(inventory=cfg, rows=rows))
    for name in PROBES:
        matched = [r for r in rows if r["name"] == name and r["status"] == "ok"]
        fingerprints = {r["template"]["sha256"] for r in matched}
        if len(fingerprints) != len(matched):
            for r in matched:
                if sum(p["template"]["sha256"] == r["template"]["sha256"] for p in matched) > 1:
                    r.update(status="mode_template_collision", effective_mode=None)
    write_json(out / f"{key}.qualification.json", dict(inventory=cfg, rows=rows, finalized=True))


@contextmanager
def sample_vram():
    stop = threading.Event()
    samples = []

    def collect():
        while not stop.is_set():
            try:
                reading = gpu_state()
                if reading:
                    samples.append(reading[0][0])
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            stop.wait(0.5)

    watcher = threading.Thread(target=collect, daemon=True)
    watcher.start()
    try:
        yield samples
    finally:
        stop.set()
        watcher.join()


def encode_files(root, row):
    images = []
    for item in row["files"]:
        data = (root / item["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Image fingerprint mismatch: {item['file']}")
        images.append(base64.b64encode(data).decode())
    return images


def required_probe(row):
    n = len(row["files"])
    if row["mosaic"]:
        return "mosaic"
    if n == 16 and row["files"][0]["size"][0] == 1024:
        return "wide16"
    if n == 32 and row.get("layout") == "separate":
        return "pairs32"
    return {3: "individual3", 8: "series8", 16: "series16", 32: "series32"}[n]


def cpu_templates(cache, out, selected, stress=False):
    inventory = engine_inventory(cache)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for key in selected or inventory:
        if key == "qwen":
            # Ollama is shared and cannot be constrained to CPU by this client.
            continue
        cfg = inventory[key]
        formats = (
            (
                ("series32", 32, []),
                (
                    "pairs32",
                    32,
                    [f"SLICE {i} {role}" for i in range(1, 17) for role in ("FIXED", "REGISTERED")],
                ),
            )
            if stress
            else (("two_tagged", 2, ["SLICE 1", "SLICE 2"]),)
        )
        try:
            with server(cache, key, cfg, out / f"{key}.cpu.log", cpu_only=True) as endpoint:
                checks = {}
                for kind, count, labels in formats:
                    row = dict(
                        labels=labels,
                        task="probe",
                        prompt="Report the first and last colors in order.",
                    )
                    imgs, _ = fixture(count, 512)
                    traces = {}
                    for mode in cfg["modes"]:
                        try:
                            traces[mode] = render_probe(
                                key, endpoint, payload(key, cfg, mode, row, imgs), labels
                            )
                        except (ValueError, OSError, KeyError) as exc:
                            traces[mode] = {"error": str(exc)}
                    unique = {p["sha256"] for p in traces.values() if "sha256" in p}
                    checks[kind] = dict(modes=traces, distinct=len(unique) == len(cfg["modes"]))
                results[key] = dict(
                    load_seconds=endpoint["load_seconds"],
                    template_sha256=endpoint["template_sha256"],
                    formats=checks,
                    distinct=all(r["distinct"] for r in checks.values()),
                )
        except (ValueError, RuntimeError, OSError) as exc:
            results[key] = {"startup_failure": str(exc)}
        print(key, results[key].get("distinct", results[key].get("startup_failure")), flush=True)
        write_json(out / "templates.json", results)


def qualification(out, key, cfg):
    target = out / f"{key}.qualification.json"
    if not target.exists():
        return {}
    doc = json.loads(target.read_text())
    if digest(doc["inventory"]) != digest(cfg):
        raise ValueError(f"Model inventory changed since qualification: {key}")
    return {(r["mode"], r["name"]): r for r in doc["rows"]}


def run_model(cache, root, out, quality, key, cfg, rows, limit, selected_modes, check):
    Q = qualification(quality, key, cfg)
    journal = out / f"{key}.jsonl"
    done = set()
    if journal.exists():
        lines = journal.read_bytes().splitlines(keepends=True)
        if lines and not lines[-1].endswith(b"\n"):
            with journal.open("r+b") as file:
                file.truncate(sum(map(len, lines[:-1])))
            lines = lines[:-1]
        done = {json.loads(line)["id"] for line in lines}
    work = []
    for mode in cfg["modes"]:
        if selected_modes and mode not in selected_modes:
            continue
        for row in rows:
            identifier = digest(
                {
                    "input": row["id"],
                    "files": [x["sha256"] for x in row["files"]],
                    "prompt": row["prompt"],
                    "labels": row["labels"],
                    "mode": mode,
                    "engine": cfg,
                }
            )
            if identifier not in done:
                q = Q.get((mode, required_probe(row)), {})
                work.append((identifier, mode, row, q))
    if limit is not None:
        work = work[:limit]
    if not work:
        return

    def execute(endpoint, items, handle):
        for identifier, mode, row, q in items:
            rec = dict(
                id=identifier,
                input=row["id"],
                model=key,
                requested_mode=mode,
                effective_mode=None,
                created_at=time.strftime("%FT%T%z"),
                qualification_status=q.get("status", "missing"),
            )
            if q.get("status") != "ok":
                rec["status"] = "unqualified_input"
            else:
                timeout = check()
                try:
                    images = encode_files(root, row)
                    body = payload(key, cfg, mode, row, images)
                    rec.update(judge(key, endpoint, body, row, mode, timeout=timeout or 900))
                except (ValueError, OSError, KeyError) as exc:
                    if (
                        endpoint
                        and endpoint.get("process")
                        and endpoint["process"].poll() is not None
                    ):
                        raise ModelUnavailable(f"{key} server exited during inference") from exc
                    rec.update(status="request_error", error=str(exc))
            if rec["status"] == "request_error" and "timed out" in rec["error"].lower():
                write_json(out / f"{key}.interrupted-request.json", rec)
                raise RuntimeError("Inference timeout; verify GPU state before resuming")
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    with journal.open("a", encoding="utf-8") as handle:
        needs_gpu = [item for item in work if item[-1].get("status") == "ok"]
        skipped = [item for item in work if item[-1].get("status") != "ok"]
        execute(None, skipped, handle)
        if needs_gpu:
            timeout = check()
            with server(
                cache, key, cfg, out / f"{key}.server.log", startup_timeout=min(500, timeout or 500)
            ) as endpoint:
                execute(endpoint, needs_gpu, handle)
