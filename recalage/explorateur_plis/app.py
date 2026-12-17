"""Gradio sur la machine locale, avec un calculateur CPU relié par SSH."""

import argparse
import atexit
import base64
import json
import os
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_TEMP_DIR", str(Path(tempfile.gettempdir()) / "projet32-explorateur-plis"))

import gradio as gr
from PIL import Image

WORKER_COMMAND = (
    'base="$HOME/projets/groupe32"; '
    'release="$base/releases/20261106-7b5f15d85c19/recalage"; '
    'export CUDA_VISIBLE_DEVICES= PYTHONPATH="$release" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; '
    'exec "$release/.venv/bin/python" -u "$base/runs/explorateur-plis-local/station.py" "$base"'
)


class RemoteCalculator:
    def __init__(self, station, key):
        self.station = station
        self.key = key
        self.process = None
        self.lock = Lock()
        atexit.register(self.close)

    def start(self):
        options = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                   "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10",
                   "-o", "ServerAliveCountMax=2"]
        if self.key:
            options.extend(["-i", str(self.key), "-o", "IdentitiesOnly=yes"])
        self.process = subprocess.Popen(
            [*options, '--', self.station, WORKER_COMMAND],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.answers = Queue()
        Thread(target=self.read_lines, args=(self.process.stdout, self.answers), daemon=True).start()

    @staticmethod
    def read_lines(stream, answers):
        try:
            for line in stream:
                answers.put(line)
        finally:
            answers.put(None)

    def close(self):
        if self.process is not None:
            if self.process.stdin is not None:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
            self.process = None

    def compute(self, settings):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self.close()
                self.start()
            try:
                self.process.stdin.write(json.dumps(settings) + "\n")
                self.process.stdin.flush()
                line = self.answers.get(timeout=90)
                if line is None:
                    raise OSError("La connexion SSH a été fermée.")
                response = json.loads(line)
            except (OSError, Empty, json.JSONDecodeError) as error:
                self.close()
                raise RuntimeError("Calculateur indisponible. Vérifie Tailscale, puis relance le calcul.") from error
            if "error" in response:
                raise ValueError(response["error"])
            return response


def format_fr(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def build(station, key=None):
    calculator = RemoteCalculator(station, key)

    def render(mode, strength, rx, ry, rz, axis, dx, dy, dz, cut_z, cut_y, zoom, zoom_mm, window, contrast,
               grid):
        raw_bspline = mode == "B-spline sans perturbation · cas 6"
        native = grid == "CT d’origine · 512 axial"
        patient = 6 if raw_bspline or mode == "Compression locale · cas 6" else 9
        try:
            result = calculator.compute({
                "patient": patient, "mode": "bspline" if raw_bspline else "local",
                "strength": strength, "radius": [rz, ry, rx], "axis": axis,
                "center_mm": [dz, dy, dx], "slice_mm": [cut_z, cut_y],
                "zoom_mm": zoom_mm if zoom else 0, "window": window, "diff_max": contrast, "native": native,
            })
        except (ValueError, RuntimeError, OSError) as error:
            raise gr.Error(str(error)) from error
        pictures = []
        for payload in result["images"]:
            with Image.open(BytesIO(base64.b64decode(payload))) as picture:
                pictures.append(picture.copy())
        fraction = 100 * result["proxy_hits"] / result["proxy_size"]
        z, y, x = result["center_zyx"]
        intro = ("**B-spline d’origine.** Les écarts HU comparent deux recalages du même CT."
                 if raw_bspline else
                 f"**Déplacement ajouté maximal** · {format_fr(result['max_added_mm'])} mm")
        readouts = []
        for name, data in zip(("Axiale", "Coronale"), result["views"], strict=True):
            readouts.append(f"**{name} {data['index']}** · {data['columns']} × {data['rows']} avant zoom"
                            f" · {data['red_pixels']} pixels rouges dans la zone affichée"
                            f" · ΔHU maximal {format_fr(data['delta_hu'], 1)}")
        center_status = "" if result["center_in_proxy"] else " · centre hors du proxy HU"
        status = (
            f"{intro}  \n"
            f"**J < 0 dans le proxy HU** · {format_fr(fraction, 4)} % "
            f"({result['proxy_hits']}/{result['proxy_size']} voxels) · "
            f"**Centre sur la grille de travail** · z={z}, y={y}, x={x}{center_status}  \n"
            + "  \n".join(readouts)
        )
        return status, *pictures

    labels = ["CT de départ", "CT après déformation", "Jacobien et zone modifiée", "Différence absolue en HU"]
    with gr.Blocks(analytics_enabled=False, title="Explorateur de plis · Projet 32",
                   fill_width=True, delete_cache=(300, 900)) as demo:
        gr.Markdown("# Explorateur de plis pulmonaires")
        gr.Markdown(
            "Compare les **mêmes coupes** avant et après modification du champ. "
            "**Rouge** · Jacobien strictement négatif. **Contour jaune** · zone où la compression peut agir. "
            "La **différence HU**, sur fond noir, fait ressortir les changements de pixels."
        )
        with gr.Row():
            mode = gr.Dropdown(
                ["Compression locale · cas 9", "Compression locale · cas 6", "B-spline sans perturbation · cas 6"],
                value="Compression locale · cas 9", label="Cas DIR-Lab",
            )
            strength = gr.Slider(0, 3, value=1.7, step=.05, label="Force de compression")
            axis = gr.Radio(["X", "Y", "Z"], value="X", label="Direction de compression")
        with gr.Row():
            rx = gr.Slider(5, 55, value=24, step=1, label="Rayon X · mm")
            ry = gr.Slider(5, 55, value=22, step=1, label="Rayon Y · mm")
            rz = gr.Slider(5, 55, value=19, step=1, label="Rayon Z · mm")
        grid = gr.Radio(["CT d’origine · 512 axial", "Grille de travail · 249 axial"],
                        value="CT d’origine · 512 axial", label="Résolution source des coupes")
        with gr.Accordion("Position du foyer et affichage", open=False):
            with gr.Row():
                dx = gr.Slider(-60, 60, value=0, step=2, label="Décalage du centre X · mm")
                dy = gr.Slider(-60, 60, value=0, step=2, label="Décalage du centre Y · mm")
                dz = gr.Slider(-60, 60, value=0, step=2, label="Décalage du centre Z · mm")
            with gr.Row():
                cut_z = gr.Slider(-50, 50, value=0, step=1, label="Écart de la coupe axiale · mm")
                cut_y = gr.Slider(-50, 50, value=0, step=1, label="Écart de la coupe coronale · mm")
                window = gr.Radio(["Poumon", "Tissus mous"], value="Poumon", label="Fenêtrage du CT")
            with gr.Row():
                zoom = gr.Checkbox(value=True, label="Agrandir autour du foyer")
                zoom_mm = gr.Slider(35, 180, value=95, step=5, label="Largeur de la zone agrandie · mm")
                contrast = gr.Slider(5, 200, value=40, step=5, label="Saturation de la carte ΔHU · HU")
        submit = gr.Button("Calculer les deux coupes", variant="primary")
        status = gr.Markdown()
        images = []
        for view in ("Vue axiale", "Vue coronale"):
            gr.Markdown(f"## {view}")
            with gr.Row(equal_height=True):
                for label in labels:
                    images.append(gr.Image(label=label, interactive=False, format="png",
                                           type="pil", buttons=["fullscreen"], height=250))
        gr.Markdown(
            "Le **proxy HU** est le comptage dans −950 < HU < −250 sur le CT fixe. "
            "La mesure du Jacobien est faite sur la grille de travail. "
            "En affichage natif, la carte et le contour sont projetés sur la coupe d’origine. "
            "En mode B-spline, le champ de recalage d’origine est utilisé et les réglages de compression "
            "s’appliquent au mode local."
        )
        inputs = [mode, strength, rx, ry, rz, axis, dx, dy, dz, cut_z, cut_y, zoom, zoom_mm, window,
                  contrast, grid]
        submit.click(render, inputs, [status, *images], api_name="explorer", concurrency_limit=1)
        demo.load(render, inputs, [status, *images], api_name=False, concurrency_limit=1)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ouvre l’explorateur de plis sur cet ordinateur.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--station", required=True, help="alias SSH ou identifiant utilisateur@hôte")
    parser.add_argument("--ssh-key", type=Path, help="clé personnelle si absente de la configuration SSH")
    args = parser.parse_args()
    build(args.station, args.ssh_key).queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, show_error=False,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
    )
