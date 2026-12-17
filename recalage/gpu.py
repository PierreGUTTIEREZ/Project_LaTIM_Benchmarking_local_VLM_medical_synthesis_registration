"""Verrou coopératif Linux. Aucun lancement sans réservation humaine explicite."""

import contextlib
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common import read_json, write_json

# Ce pilote utilise aussi C+G pour des applications de bureau dans nvidia-smi.
# Seuls ces exécutables graphiques observés sont tolérés, sous 2 Gio au départ.
DESKTOP = {
    "/usr/bin/nautilus",
    "/usr/bin/gnome-text-editor",
    "/usr/bin/ptyxis",
    "/usr/bin/papers",
    "/usr/bin/loupe",
    "/usr/bin/gnome-shell",
    "/usr/bin/Xwayland",
}


def compute_processes(allow_ours=False):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"],
        text=True,
    )
    blockers = []
    for line in output.splitlines():
        pid, _, command = line.partition(",")
        command = command.strip()
        executable = command.split()[0] if command else ""
        graphical = executable in DESKTOP or (
            executable in {"/opt/google/chrome/chrome", "/usr/share/code/code"}
            and "--type=gpu-process" in command
        )
        ours = allow_ours and (
            pid.strip() == str(os.getpid()) or executable == "/usr/local/lib/ollama/llama-server"
        )
        if not graphical and not ours:
            blockers.append({"pid": pid.strip(), "executable": executable})
    return blockers


def gpu_memory():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    memory, utilization = [float(x.strip()) for x in output.splitlines()[0].split(",")]
    return memory, utilization


def reservation_end(record, scope, now):
    if not record["enabled"] or not record["agreement"].strip():
        raise RuntimeError("GPU désactivé : renseigner un créneau réellement convenu")
    start = datetime.fromisoformat(record["start"])
    end = datetime.fromisoformat(record["end"]) if record["end"] is not None else None
    authorized = record.get("operator_authorized") is True and scope == record.get("scope")
    if end is None:
        if not authorized or scope != "final":
            raise RuntimeError("Une campagne continue exige l'accord explicite pour cette phase")
    elif not record["shared_lock_adopted"]:
        if not (
            authorized
            and scope in {"pilot", "final", "learning"}
            and end - start <= timedelta(minutes=62)
        ):
            raise RuntimeError(
                "Verrou non adopté : seule une autorisation explicite de campagne bornée est admise"
            )
    if now < start or (end is not None and now >= end) or record["group"] != "groupe32":
        raise RuntimeError("Hors du créneau du groupe32")
    return end


def require_exclusive_gpu():
    processes = compute_processes()
    memory, activity = gpu_memory()
    from judges import api

    loaded = api("ps")["models"]
    if processes or activity > 10 or memory > 2048 or loaded:
        raise RuntimeError(
            f"GPU occupé : calculs={processes}, VRAM={memory:.0f} MiB, "
            f"activité={activity:.0f} %, modèles chargés={len(loaded)} ; aucun processus évincé"
        )


@contextlib.contextmanager
def gpu_session(reservation, scope=None, *, inherit_lock=False, admission=None):
    record = read_json(reservation)
    end = reservation_end(record, scope, datetime.now(timezone.utc))
    path = Path(record["lock"])
    if not path.parent.exists():
        raise RuntimeError("Le chemin de coordination commun n'est pas encore adopté")
    import fcntl  # Serveur Linux seulement ; aucun GPU touché avant ces vérifications.

    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (admission or require_exclusive_gpu)()
        started = datetime.now(timezone.utc).isoformat()
        receipt = (
            path.parent / "campagnes" / f"groupe32-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        )
        state = {
            "reservation": record,
            "command": sys.argv,
            "tmux": os.getenv("TMUX"),
            "started": started,
            "status": "running",
        }
        write_json(receipt, state)
        try:
            yield (end, lock.fileno()) if inherit_lock else end
        finally:
            state.update(status="client_finished", ended=datetime.now(timezone.utc).isoformat())
            write_json(receipt, state)


def check_deadline(end):
    if end is not None and datetime.now(timezone.utc) + timedelta(minutes=5) >= end:
        raise RuntimeError(
            "Moins de 5 minutes de créneau : reprendre plus tard avec le même dossier"
        )
