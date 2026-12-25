#!/usr/bin/env python3
"""True apples-to-apples HANCOCK comparison: ``pathology_ie`` (v3 & v4 Hybrid) vs. ``pathology_text``.

Strict fairness & privacy guarantees:
- Strictly read-only on ``--hancock-dir`` and ``--pathology-text-dir``.
- NEVER copies raw HANCOCK patient text or prompts into ``pathology_ie``.
- Evaluates every system on the **exact same balanced HANCOCK patient IDs**
  (``n_stated`` notes where grade IS stated in text + ``n_silent`` notes where grade is
  omitted from text), matching ``pathology_text``'s exact ``note_states_grade`` split!
- Interleaves live ``v3`` and ``v4_hybrid`` per document to eliminate M1 thermal bias.
- Saves aggregate JSON/CSV + 2-panel comparison plot ``results/plots/09_hancock_apples_to_apples.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathology_ie.comparison import canonicalize_shared_value
from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.v3 import V3OllamaClient, V3Options, run_v3_document
from pathology_ie.v4 import run_v4_hybrid_document

_G_CODE_RE = re.compile(r"(?<![A-Za-z0-9])G([1-3])(?![A-Za-z0-9])")
_GRADE_PHRASE_RE = re.compile(r"\bgrade\s*[:=\-]?\s*(1|2|3|III|II|I)\b", re.I)
_ROMAN_TO_G = {"I": "G1", "II": "G2", "III": "G3", "1": "G1", "2": "G2", "3": "G3"}
_CHOICE_LINE_RE = re.compile(r"^\s*([1-9])\s*[\.\):]\s*(.+)$")


def _extract_grade_mentions(text: str) -> set[str]:
    found: set[str] = set()
    for m in _G_CODE_RE.finditer(text):
        found.add(f"G{m.group(1)}")
    for m in _GRADE_PHRASE_RE.finditer(text):
        g = _ROMAN_TO_G.get(m.group(1).upper())
        if g:
            found.add(g)
    return found


def _load_hancock_grade_cases(hancock_dir: Path) -> list[dict[str, Any]]:
    """Load HANCOCK cases with known G1/G2/G3 table grade and stated-vs-silent flag."""
    structured_path = hancock_dir / "StructuredData" / "pathological_data.json"
    if not structured_path.exists():
        # Fallback direct path
        candidates = list(hancock_dir.rglob("pathological_data.json"))
        if not candidates:
            raise FileNotFoundError(f"pathological_data.json not found under {hancock_dir}")
        structured_path = candidates[0]

    reports_candidates = [p for p in hancock_dir.rglob("reports_english") if p.is_dir()]
    if not reports_candidates:
        raise FileNotFoundError(f"reports_english directory not found under {hancock_dir}")
    reports_dir = reports_candidates[0]
    histories_candidates = [p for p in hancock_dir.rglob("histories_english") if p.is_dir()]
    histories_dir = histories_candidates[0] if histories_candidates else None

    rows = json.loads(structured_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = []
    for row in rows:
        pid = str(row.get("patient_id") or "").strip()
        if not pid:
            continue
        grading = str(row.get("grading") or "").strip()
        if grading not in {"G1", "G2", "G3"}:
            continue
        rp = reports_dir / f"SurgeryReport_{pid}.txt"
        if not rp.exists():
            continue
        text = rp.read_text(encoding="utf-8", errors="replace")
        if histories_dir is not None:
            hp = histories_dir / f"SurgeryReport_History_{pid}.txt"
            if hp.exists():
                text = text + "\n" + hp.read_text(encoding="utf-8", errors="replace")
        mentions = _extract_grade_mentions(text)
        states_gold = grading in mentions
        cases.append(
            {
                "patient_id": pid,
                "gold_grade": grading,
                "states_gold": states_gold,
                "text": text,
            }
        )
    return cases


def _select_balanced_hancock(
    cases: list[dict[str, Any]],
    n_stated: int,
    n_silent: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    stated = [c for c in cases if c["states_gold"]]
    silent = [c for c in cases if not c["states_gold"]]

    def _strat_pick(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        by_g: dict[str, list[dict[str, Any]]] = {"G1": [], "G2": [], "G3": []}
        for c in pool:
            by_g[c["gold_grade"]].append(c)
        for items in by_g.values():
            rng.shuffle(items)
        out: list[dict[str, Any]] = []
        order = ["G1", "G2", "G3"]
        i = 0
        while len(out) < k and any(by_g.values()):
            g = order[i % 3]
            if by_g[g]:
                out.append(by_g[g].pop(0))
            i += 1
        return out

    return _strat_pick(stated, n_stated) + _strat_pick(silent, n_silent)


def _parse_pt_hancock_pred(output: str | None, prompt: str | None) -> str | None:
    """Parse a pathology_text HANCOCK grade prediction (choice index or free text) -> 'G1'|'G2'|'G3'|None."""
    if not output:
        return None
    s = output.strip()
    low = s.lower()
    if not low or low.startswith(("none", "not documented", "unknown", "ambiguous", "null")):
        return None

    # Choice picker format: output starts with option digit 1..9 -> look up option line in prompt
    m_num = re.match(r"^([1-9])\b", s)
    if m_num and prompt:
        idx_str = m_num.group(1)
        for line in prompt.splitlines():
            cm = _CHOICE_LINE_RE.match(line)
            if cm and cm.group(1) == idx_str:
                opt_text = cm.group(2)
                mentions = _extract_grade_mentions(opt_text)
                if len(mentions) == 1:
                    return next(iter(mentions))
                canon = canonicalize_shared_value("histologic_grade", opt_text)
                if canon in {"G1", "G2", "G3"}:
                    return canon
                return None

    # Direct grade mention in output text
    mentions = _extract_grade_mentions(s)
    if len(mentions) == 1:
        return next(iter(mentions))
    canon = canonicalize_shared_value("histologic_grade", s)
    return canon if canon in {"G1", "G2", "G3"} else None


def _load_pt_hancock_preds(jsonl_path: Path, target_pids: set[str]) -> dict[str, str | None]:
    preds: dict[str, str | None] = {}
    if not jsonl_path.exists():
        return preds
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = str(row.get("patient_id") or row.get("report_id") or "").strip()
            if pid in target_pids:
                preds[pid] = _parse_pt_hancock_pred(row.get("output"), row.get("prompt"))
    return preds


def _score_hancock_system(
    cases: list[dict[str, Any]],
    preds_by_pid: dict[str, str | None],
    *,
    system_name: str,
    latency_s: float | None = None,
    avg_calls: float | None = None,
    avg_locked: float | None = None,
) -> dict[str, Any]:
    stated_total = stated_ok = 0
    silent_total = silent_abstain = 0

    for c in cases:
        pid = c["patient_id"]
        gold = c["gold_grade"]
        pred = preds_by_pid.get(pid)
        if c["states_gold"]:
            stated_total += 1
            if pred == gold:
                stated_ok += 1
        else:
            silent_total += 1
            if pred is None:
                silent_abstain += 1

    stated_acc = stated_ok / max(stated_total, 1)
    silent_acc = silent_abstain / max(silent_total, 1)
    bal_acc = 0.5 * (stated_acc + silent_acc)
    overall_acc = (stated_ok + silent_abstain) / max(stated_total + silent_total, 1)

    return {
        "system": system_name,
        "n_docs": len(cases),
        "n_stated": stated_total,
        "n_silent": silent_total,
        "stated_grade_acc": round(stated_acc, 4),
        "silent_abstention_acc": round(silent_acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "overall_accuracy": round(overall_acc, 4),
        "latency_s_per_doc": round(latency_s, 2) if latency_s is not None else None,
        "avg_llm_calls": round(avg_calls, 2) if avg_calls is not None else None,
        "avg_stage1_locked": round(avg_locked, 2) if avg_locked is not None else None,
    }


def _plot_hancock(summaries: list[dict[str, Any]], out_path: Path, n_stated: int, n_silent: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)

    ax = axes[0]
    names = [s["system"] for s in summaries]
    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, [s["stated_grade_acc"] for s in summaries], width=w, label=f"Stated Grade Acc (n={n_stated})", color="#0f766e")
    ax.bar(x, [s["silent_abstention_acc"] for s in summaries], width=w, label=f"Silent Abstention (n={n_silent})", color="#d97706")
    ax.bar(x + w, [s["balanced_accuracy"] for s in summaries], width=w, label="Balanced Acc", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score (0–1)")
    ax.set_title(f"HANCOCK Zero-Shot Apples-to-Apples (n={n_stated + n_silent})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="lower right")

    ax2 = axes[1]
    h_offsets = {
        "pt_gemma_choice": (-145, 6),
        "ie_v4_hybrid_qwen3.5_4b": (-168, -18),
        "pt_gemma_base": (-130, 8),
        "ie_v3_qwen3.5_4b": (-140, -18),
        "pt_v3_seed42": (-105, 6),
        "pt_gemma_sft": (-105, 6),
    }
    for s in summaries:
        st = s["stated_grade_acc"]
        ab = s["silent_abstention_acc"]
        is_ie = s["system"].startswith("ie_")
        color = "#0f766e" if is_ie else "#1d4ed8"
        marker = "D" if is_ie else "o"
        ax2.scatter([ab], [st], s=110, c=color, marker=marker, edgecolors="#0f172a", linewidths=0.9, zorder=4)
        dx, dy = h_offsets.get(s["system"], (-110, 6))
        ax2.annotate(
            s["system"],
            xy=(ab, st),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
        )
    ax2.set_xlim(0.5, 1.06)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel("Silent-Note Abstention Accuracy (No Hallucination)")
    ax2.set_ylabel("Stated-in-Text Grade Recall / Accuracy")
    ax2.set_title("Recall vs. Abstention Frontier on HANCOCK")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "HANCOCK External Generalization (Zero Knowledge Sharing): pathology_ie v3 & v4 Hybrid vs. pathology_text",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Apples-to-apples HANCOCK comparison.")
    parser.add_argument("--hancock-dir", type=str, default=os.environ.get("HANCOCK_DATA_DIR", ""))
    parser.add_argument("--pathology-text-dir", type=str, default=os.environ.get("PATHOLOGY_TEXT_DIR", ""))
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "config_v3.yaml"))
    parser.add_argument("--model", type=str, default="qwen3.5:4b")
    parser.add_argument("--n-stated", type=int, default=10)
    parser.add_argument("--n-silent", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results"))
    args = parser.parse_args()

    if not args.hancock_dir:
        raise SystemExit("Provide --hancock-dir or set HANCOCK_DATA_DIR")

    hancock_dir = Path(args.hancock_dir)
    pt_dir = Path(args.pathology_text_dir) if args.pathology_text_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cases = _load_hancock_grade_cases(hancock_dir)
    cases = _select_balanced_hancock(all_cases, args.n_stated, args.n_silent, seed=args.seed)
    target_pids = {c["patient_id"] for c in cases}
    print(
        f"[HANCOCK Apples-to-Apples] Selected {len(cases)} balanced cases "
        f"({sum(c['states_gold'] for c in cases)} stated + {sum(not c['states_gold'] for c in cases)} silent)."
    )

    cfg = load_config(Path(args.config))
    opts = V3Options.from_config(cfg)
    client = V3OllamaClient(cfg)

    v3_preds: dict[str, str | None] = {}
    v4_preds: dict[str, str | None] = {}
    v3_lats: list[float] = []
    v4_lats: list[float] = []
    v3_calls: list[int] = []
    v4_calls: list[int] = []
    v4_locked: list[int] = []

    try:
        for i, c in enumerate(cases, start=1):
            pid = c["patient_id"]
            doc = ingest_text(c["text"], doc_id=f"hancock_{pid}")

            # Interleave v3 and v4_hybrid per document to eliminate thermal drift
            t0 = time.perf_counter()
            r3 = run_v3_document(doc, args.model, cfg, client, options=opts)
            dt3 = time.perf_counter() - t0
            g3 = canonicalize_shared_value("histologic_grade", (r3.fields.get("histologic_grade") or {}).get("value"))
            v3_preds[pid] = g3 if g3 in {"G1", "G2", "G3"} else None
            v3_lats.append(dt3)
            v3_calls.append(r3.total_llm_calls)

            t1 = time.perf_counter()
            r4 = run_v4_hybrid_document(doc, args.model, cfg, client, options=opts)
            dt4 = time.perf_counter() - t1
            g4 = canonicalize_shared_value(
                "histologic_grade", (r4.v3_result.fields.get("histologic_grade") or {}).get("value")
            )
            v4_preds[pid] = g4 if g4 in {"G1", "G2", "G3"} else None
            v4_lats.append(dt4)
            v4_calls.append(r4.v3_result.total_llm_calls)
            v4_locked.append(len(r4.deterministic_locked_fields))

            tag = "STATED" if c["states_gold"] else "SILENT"
            print(
                f"  [{i:02d}/{len(cases)}] {tag:6s} | v3={v3_preds[pid]} ({dt3:.1f}s, {r3.total_llm_calls}c) "
                f"| v4_hybrid={v4_preds[pid]} ({dt4:.1f}s, {r4.v3_result.total_llm_calls}c, locked={len(r4.deterministic_locked_fields)})",
                flush=True,
            )
    finally:
        client.unload_model(args.model)
        client.close()

    summaries: list[dict[str, Any]] = []
    if pt_dir and pt_dir.exists():
        pt_files = [
            ("pt_gemma_base", pt_dir / "results/predictions/hancock_grade_gemma_base.jsonl"),
            ("pt_gemma_sft", pt_dir / "results/predictions/hancock_grade_gemma_sft.jsonl"),
            ("pt_gemma_choice", pt_dir / "results/predictions/hancock_grade_gemma_choice.jsonl"),
            ("pt_v3_seed42", pt_dir / "results/v3/preds/hancock_grade_v3_seed42.jsonl"),
        ]
        for sname, fpath in pt_files:
            if fpath.exists():
                preds = _load_pt_hancock_preds(fpath, target_pids)
                summaries.append(_score_hancock_system(cases, preds, system_name=sname))

    summaries.append(
        _score_hancock_system(
            cases,
            v3_preds,
            system_name=f"ie_v3_{args.model.replace(':', '_')}",
            latency_s=sum(v3_lats) / max(len(v3_lats), 1),
            avg_calls=sum(v3_calls) / max(len(v3_calls), 1),
        )
    )
    summaries.append(
        _score_hancock_system(
            cases,
            v4_preds,
            system_name=f"ie_v4_hybrid_{args.model.replace(':', '_')}",
            latency_s=sum(v4_lats) / max(len(v4_lats), 1),
            avg_calls=sum(v4_calls) / max(len(v4_calls), 1),
            avg_locked=sum(v4_locked) / max(len(v4_locked), 1),
        )
    )

    payload = {
        "benchmark": "HANCOCK zero-shot apples-to-apples (histologic_grade, stated vs silent, zero knowledge sharing)",
        "n_docs": len(cases),
        "n_stated": args.n_stated,
        "n_silent": args.n_silent,
        "seed": args.seed,
        "summaries": summaries,
    }
    json_out = out_dir / "hancock_apples_to_apples.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_out = out_dir / "hancock_apples_to_apples.csv"
    fnames = [
        "system", "n_docs", "n_stated", "n_silent",
        "stated_grade_acc", "silent_abstention_acc", "balanced_accuracy", "overall_accuracy",
        "latency_s_per_doc", "avg_llm_calls", "avg_stage1_locked",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fnames)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k) for k in fnames})

    plot_out = out_dir / "plots" / "09_hancock_apples_to_apples.png"
    _plot_hancock(summaries, plot_out, args.n_stated, args.n_silent)

    print("\n=== APPLES-TO-APPLES HANCOCK SUMMARY ===")
    for s in summaries:
        print(
            f"  {s['system']:28s} | stated={s['stated_grade_acc']:.3f} | silent_abs={s['silent_abstention_acc']:.3f} "
            f"| bal_acc={s['balanced_accuracy']:.3f} | lat={s['latency_s_per_doc']}s | calls={s['avg_llm_calls']} | locked={s['avg_stage1_locked']}"
        )
    print(f"\nSaved: {json_out}\nSaved: {csv_out}\nSaved: {plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
