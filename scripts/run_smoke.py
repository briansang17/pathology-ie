#!/usr/bin/env python3
"""Run a Slice 1 smoke test of all 4 configurations on sample synthetic reports via local Ollama."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_path
from pathology_ie.logging_utils import configure_logging
from pathology_ie.ollama_client import LocalOllamaClient
from pathology_ie.pipeline import ALL_CONFIGS, PathologyPipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run all 4 pathology IE configurations on sample reports using local Ollama."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "synthetic_samples",
        help="Path to a report file or directory of TXT/JSON reports.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model key/tag from configs/config.yaml (defaults to models.default_model).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "smoke_results.json",
        help="Path to save full JSON results (including Ollama version & model digest).",
    )
    parser.add_argument(
        "--no-unload",
        action="store_true",
        help="Keep model loaded after finishing the batch.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_logging(cfg.logging.level, json_format=cfg.logging.json_format)
    model_tag = args.model or cfg.models.default_model

    docs = ingest_path(args.input)
    if not docs:
        print(f"No .txt/.json reports found at {args.input}", file=sys.stderr)
        return 1

    client = LocalOllamaClient(cfg)
    try:
        meta = client.get_runtime_metadata(model_tag)
        print(
            f"Running {len(docs)} documents across {list(ALL_CONFIGS)} on "
            f"model={meta.model_tag} (digest={meta.model_digest[:12]}..., "
            f"ollama={meta.ollama_version}, think_disabled={meta.think_disabled}, "
            f"num_ctx={meta.num_ctx}, seed={meta.seed}, temp={meta.temperature})"
        )
        pipeline = PathologyPipeline(cfg, client)
        batch_results = pipeline.run_batch(
            docs, model_tag, unload_after=not args.no_unload
        )
    finally:
        client.close()

    serialized = []
    print("\nSummary:")
    header = f"{'Doc ID':26s} | {'Config':10s} | {'Status':6s} | {'Calls':5s} | {'NonNull':7s} | {'Verified':8s} | {'Flags':5s} | {'Repairs':7s} | {'Unres':5s} | {'ms':8s}"
    print(header)
    print("-" * len(header))

    for doc_results in batch_results:
        doc_bundle = {}
        for cfg_name in ALL_CONFIGS:
            res = doc_results[cfg_name]
            doc_bundle[cfg_name] = res.to_dict()
            non_null = sum(
                1 for f in res.fields.values() if isinstance(f, dict) and f.get("value") is not None
            )
            verified = (
                sum(1 for vr in res.validation_results.values() if vr.verified)
                if res.validation_results
                else 0
            )
            flags = 0
            if res.validation_results:
                flags += sum(len(vr.issues) for vr in res.validation_results.values())
            if res.review_flags:
                flags += sum(len(v) for v in res.review_flags.values())
            print(
                f"{res.doc_id:26s} | {cfg_name:10s} | {res.status:6s} | "
                f"{res.total_llm_calls:5d} | {non_null:7d} | {verified:8d} | "
                f"{flags:5d} | {len(res.repair_trace):7d} | {len(res.unresolved_fields):5d} | "
                f"{res.total_latency_ms:8.1f}"
            )
        serialized.append(doc_bundle)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
