"""Contrôle CPU de la configuration et du processeur, sans charger les poids."""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from common import read_json, write_json

metadata = read_json(sys.argv[1])["models"]["tencent/WeVisOne-VL-4B"]
snapshot = metadata["snapshot"]
cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True)
processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
message = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": Image.new("RGB", (128, 128), "grey")},
            {"type": "text", "text": 'Return JSON {"score": 50, "reason": "synthetic fixture"}.'},
        ],
    }
]
inputs = processor.apply_chat_template(
    message, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
)
result = {
    "gpu_used": False,
    "weights_loaded": False,
    "model_type": cfg.model_type,
    "transformers_class_known": type(cfg) in AutoModelForImageTextToText._model_mapping,
    "input_tokens": int(inputs["input_ids"].shape[1]),
    "revision": metadata["revision"],
    "judgment_capability": "not tested: requires the future inference pilot",
}
write_json(sys.argv[2], result)
print(result)
