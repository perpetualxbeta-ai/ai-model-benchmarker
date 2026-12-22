"""Estimate tokens and cost per model offline, without calling any provider.

Input tokens are counted on the real prompts. Output tokens are counted on each
query's ``expected.sample_output``, so they show how one fixed answer tokenizes
on each model, not how much that model would really write. Hidden reasoning
tokens, which providers bill as output, are not included, nor is the small
per-message chat template overhead.

litellm's own fallback isn't usable for this: without Hugging Face access it
counts every model with OpenAI's tokenizer, so all models look identical.

    npm install --prefix .tokenizers @lenml/tokenizer-gemma3 @lenml/tokenizer-llama3_2 @anthropic-ai/tokenizer
    python estimate_tokens.py --queries queries.kyc.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tokenizers import Tokenizer

from benchmarker import DEFAULT_CONFIG, ROOT, TIER_ORDER, ModelConfig, load_queries, load_tier_candidates
from metrics import summarize


@dataclass(slots=True, frozen=True)
class TokenizerSpec:
    match: str
    path: str
    quality: str


# First match on the model ID wins.
TOKENIZERS = (
    TokenizerSpec("llama-3", "@lenml/tokenizer-llama3_2/models/tokenizer.json", "exact vocabulary"),
    TokenizerSpec("llama3", "@lenml/tokenizer-llama3_2/models/tokenizer.json", "exact vocabulary"),
    # Google's SDK maps Gemini 2.x and 3.0 to Gemma 3's tokenizer and newer models to Gemma 4's.
    TokenizerSpec("gemini", "@lenml/tokenizer-gemma3/models/tokenizer.json", "close proxy (Gemma 3)"),
    # Anthropic has published no tokenizer since Claude 2.
    TokenizerSpec("claude", "@anthropic-ai/tokenizer/claude.json", "rough proxy (Claude 2)"),
)


def spec_for(model: str) -> TokenizerSpec:
    for spec in TOKENIZERS:
        if spec.match in model:
            return spec
    raise SystemExit(f"No offline tokenizer configured for {model}")


def load_tokenizer(spec: TokenizerSpec, root: Path) -> Any:
    path = root / "node_modules" / spec.path
    if not path.exists():
        raise SystemExit(f"Missing {path}. See the npm install command at the top of estimate_tokens.py.")
    if spec.match == "claude":
        return _legacy_claude(path)
    return Tokenizer.from_file(str(path))


def _legacy_claude(path: Path) -> Any:
    """Anthropic's file is in tiktoken's format rather than Hugging Face's."""
    import base64

    import tiktoken

    raw = json.loads(path.read_text(encoding="utf-8"))
    ranks: dict[bytes, int] = {}
    for line in raw["bpe_ranks"].splitlines():
        _, offset, *tokens = line.split(" ")
        ranks |= {base64.b64decode(t): int(offset) + i for i, t in enumerate(tokens)}
    return tiktoken.Encoding(
        name="claude-legacy", pat_str=raw["pat_str"], mergeable_ranks=ranks, special_tokens=raw["special_tokens"]
    )


def count(tokenizer: Any, text: str) -> int:
    if isinstance(tokenizer, Tokenizer):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    return len(tokenizer.encode(text, disallowed_special=()))


def estimate(models: Sequence[ModelConfig], queries_path: Path, tokenizer_root: Path) -> pd.DataFrame:
    """One row per model and query, with the columns ``metrics.summarize`` expects."""
    raw = {q["id"]: q for q in json.loads(queries_path.read_text(encoding="utf-8"))["queries"]}
    queries = load_queries(queries_path, None, None)
    missing = [q.id for q in queries if not raw[q.id].get("expected", {}).get("sample_output")]
    if missing:
        raise SystemExit(f"No expected.sample_output for: {', '.join(missing[:5])}")
    rows: list[dict[str, Any]] = []
    for model in models:
        tokenizer = load_tokenizer(spec_for(model.model), tokenizer_root)
        for q in queries:
            prompt = count(tokenizer, q.system) + count(tokenizer, q.prompt)
            completion = count(tokenizer, raw[q.id]["expected"]["sample_output"])
            rows.append(
                {
                    "tier": model.tier,
                    "model": model.model,
                    "provider": model.provider,
                    "query_id": q.id,
                    "category": q.category,
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "reasoning_tokens": 0,
                    "total_tokens": prompt + completion,
                    "ttft_s": float("nan"),
                    "latency_s": float("nan"),
                    "output_tokens_per_s": float("nan"),
                    "usage_estimated": True,
                    "error": None,
                }
            )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline token and cost estimate per model.")
    parser.add_argument("--queries", type=Path, default=ROOT / "queries.kyc.json")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tokenizers", type=Path, default=ROOT / ".tokenizers")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "token_estimate.csv")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    models = [m for tier in load_tier_candidates(config, TIER_ORDER).values() for m in tier]
    runs = estimate(models, args.queries, args.tokenizers)
    summary = summarize(runs, {m.model: m.pricing for m in models})
    columns = [
        "tier",
        "model",
        "avg_prompt_tokens",
        "avg_completion_tokens",
        "avg_total_tokens",
        "cost_per_1k_list_usd",
    ]
    summary = summary[columns].assign(tokenizer=[spec_for(m).quality for m in summary["model"]])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(args.output, index=False)
    print(summary.round(2).to_string(index=False))
    print("\nAverage total tokens by category")
    print(runs.pivot_table(index="model", columns="category", values="total_tokens", sort=False).round(0).to_string())
    print(f"\nEstimates only. Prices as of {config['last_updated']}. Written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
