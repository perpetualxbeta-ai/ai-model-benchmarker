"""Tests for the offline estimator that need no tokenizer downloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

import estimate_tokens
from benchmarker import DEFAULT_CONFIG, ROOT, TIER_ORDER, load_tier_candidates


class WordTokenizer:
    def encode(self, text: str, **_: Any) -> list[str]:
        return text.split()


def _models() -> list[Any]:
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    return [m for tier in load_tier_candidates(config, TIER_ORDER).values() for m in tier]


def test_every_configured_model_has_a_tokenizer() -> None:
    for model in _models():
        assert estimate_tokens.spec_for(model.model)


def test_counts_system_prompt_and_sample_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(estimate_tokens, "load_tokenizer", lambda *_: WordTokenizer())
    path = tmp_path / "q.json"
    query = {"id": "a", "category": "c", "prompt": "one two", "expected": {"sample_output": "x y z"}}
    path.write_text(json.dumps({"default_system_prompt": "be brief", "queries": [query]}))
    row = estimate_tokens.estimate(_models()[:1], path, tmp_path).iloc[0]
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (4, 3, 7)


def test_kyc_queries_have_sample_outputs() -> None:
    queries = json.loads((ROOT / "queries.kyc.json").read_text(encoding="utf-8"))["queries"]
    assert len(queries) == 30
    assert all(json.loads(q["expected"]["sample_output"]) for q in queries)
