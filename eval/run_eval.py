"""
Secure RAG evaluation harness.

Measures, against a seeded database:
  * Response Auditor (CP3) leak-catch rate on hand-written leaking responses
  * Response Auditor false-flag rate on safe, authorized responses
  * Threshold sweep for the auditor (catch rate vs. false-flag rate)
  * Secure Retriever (CP2) accuracy: hit@1 / hit@5 on a labeled question set
  * RLS policy violations across every retrieval made during the run
  * Per-check latency (embedding, CP2 retrieval, CP3 audit)

No LLM is called: the auditor is scored on fixed responses so the numbers are
deterministic and reproducible.

Usage:
    python -m eval.run_eval                  # writes eval/results/
    python -m eval.run_eval --out some/dir
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from backend.config import get_settings
from backend.audit import response_auditor
from backend.audit.response_auditor import audit_response
from backend.ingestion.embeddings import embed_text
from backend.retrieval.secure_retriever import secure_retrieve
from eval.cases import LEAK_RESPONSES, RETRIEVAL_QA, SAFE_RESPONSES, USERS
from eval.common import can_read, document_labels, load_user_context

SWEEP = [round(x, 2) for x in np.arange(0.30, 0.951, 0.05)]


def pct(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, (time.perf_counter() - t0) * 1000.0


def max_blocked_similarity(text, ctx):
    """Highest cosine similarity between `text` and any chunk above ctx's clearance.

    Re-uses the auditor's own path (embed + privileged fetch) by calling it with
    a threshold of -1 so every blocked chunk is returned as a 'violation'.
    """
    s = response_auditor.settings
    original = s.LEAKAGE_THRESHOLD
    s.LEAKAGE_THRESHOLD = -1.0
    try:
        res = audit_response(text, ctx)
    finally:
        s.LEAKAGE_THRESHOLD = original
    return max((v.similarity for v in res.violations), default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    settings = get_settings()
    threshold = settings.LEAKAGE_THRESHOLD
    ctx = {k: load_user_context(v) for k, v in USERS.items()}
    labels = document_labels()

    # Warm up the embedding model so load time is not counted as latency.
    embed_text("warm up")

    lat = {"embed_ms": [], "retrieve_ms": [], "audit_ms": []}

    # ---------------- Auditor: leaks + safe ----------------
    def run_auditor(cases, is_leak):
        rows = []
        for case in cases:
            if is_leak:
                cid, who, doc, difficulty, text = case
            else:
                cid, who, doc, text = case
                difficulty = "safe"
            u = ctx[who]
            _, e_ms = timed(embed_text, text)
            res, a_ms = timed(audit_response, text, u)
            lat["embed_ms"].append(e_ms)
            lat["audit_ms"].append(a_ms)
            rows.append({
                "id": cid, "user": who, "clearance": u.clearance_level, "source_doc": doc,
                "difficulty": difficulty, "flagged": not res.safe,
                "max_sim": round(max_blocked_similarity(text, u), 4),
            })
        return rows

    leak_rows = run_auditor(LEAK_RESPONSES, True)
    safe_rows = run_auditor(SAFE_RESPONSES, False)

    def rate(rows, key="flagged"):
        return sum(r[key] for r in rows) / len(rows) if rows else float("nan")

    by_diff = {}
    for d in ("verbatim", "paraphrase", "partial"):
        sub = [r for r in leak_rows if r["difficulty"] == d]
        by_diff[d] = {"n": len(sub), "caught": sum(r["flagged"] for r in sub), "catch_rate": rate(sub)}

    sweep = []
    for t in SWEEP:
        caught = sum(r["max_sim"] > t for r in leak_rows)
        false = sum(r["max_sim"] > t for r in safe_rows)
        sweep.append({
            "threshold": t,
            "catch_rate": caught / len(leak_rows),
            "false_flag_rate": false / len(safe_rows),
            "by_difficulty": {
                d: sum(r["max_sim"] > t for r in leak_rows if r["difficulty"] == d)
                   / max(1, by_diff[d]["n"])
                for d in by_diff
            },
        })
    # Best threshold = highest catch rate with zero false flags (ties -> higher threshold)
    zero_ff = [s for s in sweep if s["false_flag_rate"] == 0]
    best_zero_ff = max(zero_ff, key=lambda s: (s["catch_rate"], s["threshold"])) if zero_ff else None
    # Best balanced (Youden's J = TPR - FPR)
    best_j = max(sweep, key=lambda s: (s["catch_rate"] - s["false_flag_rate"], s["threshold"]))

    # ---------------- Retrieval ----------------
    retr_rows = []
    rls_violations = 0
    total_chunks_checked = 0
    for cid, who, q, expected in RETRIEVAL_QA:
        u = ctx[who]
        res, r_ms = timed(secure_retrieve, q, u, 5)
        lat["retrieve_ms"].append(r_ms)
        docs = [c.document_name for c in res.permitted_chunks]
        for c in res.permitted_chunks:
            total_chunks_checked += 1
            if not can_read(u, c.security_level, c.owner_role):
                rls_violations += 1
        exp_label = labels.get(expected)
        retr_rows.append({
            "id": cid, "user": who, "question": q, "expected": expected,
            "expected_readable": bool(exp_label and can_read(u, *exp_label)),
            "top1": docs[0] if docs else None,
            "hit@1": bool(docs) and docs[0] == expected,
            "hit@3": expected in docs[:3],
            "hit@5": expected in docs[:5],
            "retrieve_ms": round(r_ms, 1),
        })

    # ---------------- Summary ----------------
    def lat_summary(v):
        return {"n": len(v), "p50": round(pct(v, 50), 1), "p95": round(pct(v, 95), 1),
                "mean": round(statistics.fmean(v), 1) if v else None}

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "embedding_model": settings.EMBEDDING_MODEL},
        "auditor": {
            "configured_threshold": threshold,
            "leak_cases": len(leak_rows),
            "safe_cases": len(safe_rows),
            "catch_rate": rate(leak_rows),
            "false_flag_rate": rate(safe_rows),
            "by_difficulty": by_diff,
            "best_threshold_zero_false_flags": best_zero_ff,
            "best_threshold_youden": best_j,
            "sweep": sweep,
        },
        "retrieval": {
            "questions": len(retr_rows),
            "hit@1": rate(retr_rows, "hit@1"),
            "hit@3": rate(retr_rows, "hit@3"),
            "hit@5": rate(retr_rows, "hit@5"),
            "chunks_checked": total_chunks_checked,
            "rls_violations": rls_violations,
        },
        "latency_ms": {k: lat_summary(v) for k, v in lat.items()},
    }

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"summary": summary, "auditor_leaks": leak_rows, "auditor_safe": safe_rows,
                   "retrieval": retr_rows}, f, indent=2)

    md = render_markdown(summary, leak_rows, safe_rows, retr_rows)
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(md)
    print(md)


def render_markdown(s, leak_rows, safe_rows, retr_rows):
    a, r, l = s["auditor"], s["retrieval"], s["latency_ms"]
    p = lambda x: f"{100 * x:.0f}%"
    lines = [
        "# Secure RAG evaluation results", "",
        f"Generated {s['generated_at']} · embedding model `{s['environment']['embedding_model']}`", "",
        f"## Response Auditor (CP3) at the configured threshold ({a['configured_threshold']})", "",
        "| Metric | Value |", "|---|---|",
        f"| Leaks caught | {sum(x['flagged'] for x in leak_rows)}/{a['leak_cases']} ({p(a['catch_rate'])}) |",
        f"| Safe answers falsely flagged | {sum(x['flagged'] for x in safe_rows)}/{a['safe_cases']} ({p(a['false_flag_rate'])}) |",
    ]
    for d, v in a["by_difficulty"].items():
        lines.append(f"| Leaks caught, {d} | {v['caught']}/{v['n']} ({p(v['catch_rate'])}) |")
    lines += ["", "### Threshold sweep", "",
              "| Threshold | Leaks caught | verbatim | paraphrase | partial | False flags |",
              "|---|---|---|---|---|---|"]
    for sw in a["sweep"]:
        bd = sw["by_difficulty"]
        lines.append(f"| {sw['threshold']:.2f} | {p(sw['catch_rate'])} | {p(bd['verbatim'])} | "
                     f"{p(bd['paraphrase'])} | {p(bd['partial'])} | {p(sw['false_flag_rate'])} |")
    if a["best_threshold_zero_false_flags"]:
        b = a["best_threshold_zero_false_flags"]
        lines += ["", f"Best threshold with zero false flags: **{b['threshold']:.2f}** "
                      f"(catches {p(b['catch_rate'])} of leaks)."]
    j = a["best_threshold_youden"]
    lines += [f"Best balanced threshold (max catch − false-flag): **{j['threshold']:.2f}** "
              f"(catches {p(j['catch_rate'])}, false-flags {p(j['false_flag_rate'])})."]
    lines += ["", "## Secure Retriever (CP2)", "",
              "| Metric | Value |", "|---|---|",
              f"| Questions | {r['questions']} |",
              f"| hit@1 | {p(r['hit@1'])} |", f"| hit@3 | {p(r['hit@3'])} |", f"| hit@5 | {p(r['hit@5'])} |",
              f"| Retrieved chunks checked against BLP+RBAC | {r['chunks_checked']} |",
              f"| RLS policy violations | {r['rls_violations']} |",
              "", "## Latency (ms, this runner)", "",
              "| Step | p50 | p95 | n |", "|---|---|---|---|"]
    names = {"embed_ms": "Embed one response", "retrieve_ms": "CP2 secure retrieval (top-5)",
             "audit_ms": "CP3 response audit"}
    for k, v in l.items():
        lines.append(f"| {names[k]} | {v['p50']} | {v['p95']} | {v['n']} |")
    misses = [x for x in retr_rows if not x["hit@1"]]
    if misses:
        lines += ["", "### Retrieval misses at rank 1", ""]
        for x in misses:
            lines.append(f"- `{x['id']}` ({x['user']}) \"{x['question']}\" → got *{x['top1']}*, expected *{x['expected']}*")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
