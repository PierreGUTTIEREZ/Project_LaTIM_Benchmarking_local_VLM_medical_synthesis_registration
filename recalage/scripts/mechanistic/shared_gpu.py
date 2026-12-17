"""Marge de VRAM pour la passe visuelle en parallèle d'un calcul convenu."""

import subprocess
import time

SHARED_GPU_PAUSED = 75
LOAD_FREE_MIB = 12 * 1024
RUNTIME_FREE_MIB = 4 * 1024


class SharedVRAMPressure(RuntimeError):
    pass


def gpu_free_mib():
    try:
        reading = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        return int(reading.strip())
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        raise SharedVRAMPressure(f"Mesure de mémoire GPU indisponible ({err})") from err


class SharedVRAMGuard:
    def __init__(self):
        self.last_checked = float("-inf")

    def check(self, *, before_load=False):
        now = time.monotonic()
        if not before_load and now - self.last_checked < 2:
            return
        free = gpu_free_mib()
        self.last_checked = now
        threshold = LOAD_FREE_MIB if before_load else RUNTIME_FREE_MIB
        if free < threshold:
            timing = "avant le chargement" if before_load else "pendant l’extraction"
            raise SharedVRAMPressure(
                f"GPU partagé · {free / 1024:.1f} Gio libres {timing}, "
                f"seuil {threshold / 1024:g} Gio. Reprendre dans le même dossier."
            )
        if before_load:
            print(f"GPU partagé · {free / 1024:.1f} Gio libres avant chargement", flush=True)
