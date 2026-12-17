"""Vérifie vingt étapes CUDA sur un fantôme, sans données patients ni VLM."""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import write_json
from gpu import check_deadline, compute_processes, gpu_session
from learning import SmallUNet


def check(reservation, out):
    with gpu_session(reservation, scope="learning") as deadline:
        torch.set_num_threads(4)
        torch.manual_seed(32)
        torch.use_deterministic_algorithms(True, warn_only=True)
        model = SmallUNet().cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        pair = torch.rand(1, 2, 64, 96, 96, device="cuda")
        target = torch.zeros(1, 3, 64, 96, 96, device="cuda")
        target[:, 0] = 2
        started, losses = time.monotonic(), []
        for step in range(20):
            check_deadline(deadline)
            if step % 5 == 0 and compute_processes(allow_ours=True):
                raise RuntimeError("Autre calcul GPU détecté pendant le test CUDA")
            loss = F.mse_loss(model(pair) / 10, target / 10)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        torch.cuda.synchronize()
        if not losses[-1] < losses[0]:
            raise RuntimeError("Le test CUDA synthétique ne réduit pas la loss")
        result = {
            "synthetic_only": True,
            "status": "passed",
            "steps": 20,
            "first_loss": losses[0],
            "last_loss": losses[-1],
            "seconds": time.monotonic() - started,
            "gpu": torch.cuda.get_device_name(),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        write_json(out, result)
        print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reservation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(args.reservation, args.out)
