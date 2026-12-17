"""Deux moteurs locaux, un contrat JSON. Une erreur reste une erreur, sans score."""

import base64
import json
import urllib.request

from PIL import Image

SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 100},
        "reason": {"type": "string", "minLength": 1, "maxLength": 240},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}
FORMAT_INSTRUCTION = (
    "Return only the JSON object with score and reason. "
    "Keep reason under 40 words and at most 240 characters. "
)
PROMPTS = {
    "plausibility": (
        "This mosaic shows sections of ONE deformed thoracic CT, in native volume axes. "
        "No target CT is provided. Rate ONLY anatomical plausibility: continuity and shape of "
        "lung tissue, vessels, airways, diaphragm and chest wall. Do not rate target alignment. "
        "A rigid change of position alone is not an anatomical defect; genuine disease is not "
        "automatically a deformation artifact. Fixed lung window, black letterboxing. "
        "Give an integer score 0 (severe visible anatomical disruption) to 100 (no visible "
        "anatomical disruption) and a short reason describing visible evidence and uncertainty. "
        'Return ONLY JSON: {"score": integer, "reason": string}. No clinical diagnosis.'
    ),
    "alignment": (
        "This mosaic shows corresponding sections of a fused thoracic CT pair. "
        "RED is the fixed target; GREEN+BLUE (cyan) is the registered moving CT. "
        "Matching intensities appear grey; red/cyan double edges indicate disagreement. "
        "Rate ONLY geometric alignment of corresponding vessels, airways, lung boundaries, "
        "diaphragm and chest wall, not the standalone plausibility of either CT. "
        "Breathing can change intensities. Fixed lung window, black letterboxing. "
        "Give an integer score 0 (gross mismatch) to 100 (no visible geometric mismatch) "
        "and a short reason describing visible evidence and uncertainty. "
        'Return ONLY JSON: {"score": integer, "reason": string}. No clinical diagnosis.'
    ),
}
PROMPTS = {condition: prompt + " " + FORMAT_INSTRUCTION for condition, prompt in PROMPTS.items()}


def validate(text):
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {"score", "reason"}:
        raise ValueError("Objet attendu : score, reason uniquement")
    if type(value["score"]) is not int or not 0 <= value["score"] <= 100:
        raise ValueError("Score entier entre 0 et 100 attendu")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("Justification vide")
    if len(value["reason"]) > 240:
        raise ValueError("Justification au-delà du budget de 240 caractères")
    return value


def api(endpoint, payload=None, timeout=300):
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def json_tokenizer_data(tokenizer):
    """Compatibilité locale : lm-format-enforcer 0.11 et Transformers 5.

    L'alias est limité au processus Python ; aucun paquet installé n'est modifié.
    """
    import transformers.tokenization_utils as compat
    from transformers import PreTrainedTokenizerBase

    if not hasattr(compat, "PreTrainedTokenizerBase"):
        compat.PreTrainedTokenizerBase = PreTrainedTokenizerBase
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data

    return build_token_enforcer_tokenizer_data(tokenizer)


class OllamaJudge:
    def __init__(self, model, options):
        self.model, self.options = model, options.copy()

    def judge(self, image, prompt):
        options = self.options.copy()
        thinking = options.pop("think")
        payload = {
            "model": self.model,
            "stream": False,
            "format": SCHEMA,
            "think": thinking,
            "keep_alive": "5m",
            "options": options,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [base64.b64encode(image.read_bytes()).decode()],
                }
            ],
        }
        response = api("chat", payload)
        return response["message"]["content"], response

    def close(self):
        # Seulement le modèle chargé par notre campagne, pendant notre créneau.
        api("generate", {"model": self.model, "keep_alive": 0})


class TencentJudge:
    """Essai de génération textuelle du checkpoint, sans décodeur de masques.

    Ce mode n'est pas une tâche officielle WeVisOne. Le pilote doit démontrer
    qu'il peut produire un jugement avant de l'inclure comme juge exploitable.
    """

    def __init__(self, snapshot):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        self.tokenizer_data = json_tokenizer_data(self.processor.tokenizer)
        self.model = AutoModelForImageTextToText.from_pretrained(
            snapshot,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        self.model.eval()

    def judge(self, image, prompt):
        from importlib.metadata import version

        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_transformers_prefix_allowed_tokens_fn,
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.open(image)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda:0")
        prefix = build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer_data, JsonSchemaParser(SCHEMA)
        )
        with self.torch.inference_mode():
            tokens = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=384, prefix_allowed_tokens_fn=prefix
            )
        generated = tokens[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        return text, {
            "generated_tokens": int(generated.shape[1]),
            "engine": "transformers",
            "quantization": "none",
            "dtype": "bfloat16",
            "thinking_control": "no explicit checkpoint switch; output restricted to score/reason JSON",
            "decoding": "lm-format-enforcer JSON schema token filtering; no post-hoc score extraction",
            "lm_format_enforcer_version": version("lm-format-enforcer"),
        }

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()
