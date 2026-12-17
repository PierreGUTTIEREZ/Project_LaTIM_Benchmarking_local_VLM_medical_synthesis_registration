"""nvidia-smi est simulé : aucun GPU requis pour ces vérifications."""

import os

import gpu


def test_desktop_does_not_hide_real_compute(monkeypatch):
    output = (
        "10337, /usr/bin/nautilus\n"
        "12, /opt/google/chrome/chrome --type=gpu-process\n"
        "13, /usr/share/code/code --type=gpu-process\n"
        "44, /home/student/other/.venv/bin/python\n"
    )
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *a, **k: output)
    assert gpu.compute_processes() == [
        {"pid": "44", "executable": "/home/student/other/.venv/bin/python"}
    ]


def test_only_our_pid_and_ollama_are_allowed_during_run(monkeypatch):
    output = f"{os.getpid()}, /group/python\n99, /usr/local/lib/ollama/llama-server\n"
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *a, **k: output)
    assert len(gpu.compute_processes()) == 2
    assert gpu.compute_processes(allow_ours=True) == []
