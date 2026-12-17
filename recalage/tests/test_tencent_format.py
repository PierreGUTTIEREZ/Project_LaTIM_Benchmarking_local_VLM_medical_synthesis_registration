"""Vrai tokenizer public, séquences synthétiques ; aucun chargement de poids/GPU."""

import json
import os

import pytest


def test_real_tokenizer_accepts_json_and_rejects_plain_text():
    pytest.importorskip("lmformatenforcer")
    metadata = os.environ.get("G32_MODELS_METADATA")
    if not metadata:
        pytest.skip("Définir G32_MODELS_METADATA sur le serveur pour ce test CPU")
    import torch
    from transformers import AutoProcessor

    from judges import SCHEMA, json_tokenizer_data, validate

    snapshot = json.load(open(metadata))["models"]["tencent/WeVisOne-VL-4B"]["snapshot"]
    tokenizer = AutoProcessor.from_pretrained(snapshot, local_files_only=True).tokenizer
    data = json_tokenizer_data(tokenizer)
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )

    prefix = build_transformers_prefix_allowed_tokens_fn(data, JsonSchemaParser(SCHEMA))
    tokens = tokenizer.encode("Synthetic fixture, no medical data.", add_special_tokens=False)
    plain = tokenizer.encode("Score: 42", add_special_tokens=False)
    assert plain[0] not in prefix(0, torch.tensor(tokens))
    target = '{"score":42,"reason":"synthetic fixture"}'
    for token in tokenizer.encode(target, add_special_tokens=False):
        assert token in prefix(0, torch.tensor(tokens))
        tokens.append(token)
    assert tokenizer.eos_token_id in prefix(0, torch.tensor(tokens))
    assert validate(target)["score"] == 42
    assert not torch.cuda.is_initialized()
