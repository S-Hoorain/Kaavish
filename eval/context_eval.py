"""Score what the LLM would actually see: retrieve(question, k=5), with whatever stages are switched on.

    python eval/context_eval.py --tag "laptop: top_n 50, dedupe, cite_lane"

Why a separate script: run_eval.py scores the first 5 and 10 of a k=10 list, so passages that cite_lane adds
after the top k never count. Here the k=5 list is scored twice:
    @5    first 5 passages only (comparable with earlier hit@5 / recall@5 / MRR runs)
    @ctx  every passage returned (top 5 + cited sections), i.e. the full context given to the LLM
A gold passage folded away by dedupe (listed in `also_in`) counts as seen: its text is in the context.

Appends one row per run to reports/context_compare.csv, so runs with different settings line up.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.config import get_settings  # noqa: E402
from rag.eval.metrics import hit_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from rag.eval.questions import load_questions  # noqa: E402

COLUMNS = ["timestamp_utc", "tag", "n_questions", "hit@5", "recall@5", "mrr@5", "hit@ctx", "recall@ctx",
           "avg_passages", "avg_laws_added", "avg_dupes_folded", "seconds_per_question", "stages", "settings"]


def units_of(c) -> list[str]:
    """Units a passage covers, plus those of identical passages dedupe folded into it."""
    folded = [d["chunk_id"].split("#")[0] for d in (c.metadata or {}).get("also_in", [])]
    return list(c.unit_ids or []) + folded


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/case_derived_questions.csv")
    ap.add_argument("--tag", required=True, help="short name for this run, e.g. 'laptop: dedupe + cite_lane'")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (quick check)")
    a = ap.parse_args(argv)

    from rag.retrieval.retriever import get_retriever

    s = get_settings()
    r = get_retriever()
    qs = load_questions(ROOT / a.questions)
    if a.limit:
        qs = qs[: a.limit]
    rows, per_q = [], []
    t0 = time.time()
    for i, q in enumerate(qs, start=1):
        res = r.retrieve_with_trace(q.question, k=a.k)
        ranked = [units_of(c) for c in res.chunks]
        first5 = ranked[: a.k]
        m = {"hit@5": hit_at_k(first5, q.gold, a.k), "recall@5": recall_at_k(first5, q.gold, a.k),
             "mrr@5": reciprocal_rank(first5, q.gold),
             "hit@ctx": hit_at_k(ranked, q.gold, len(ranked)), "recall@ctx": recall_at_k(ranked, q.gold, len(ranked)),
             "passages": len(res.chunks),
             "laws_added": sum(1 for c in res.chunks if (c.metadata or {}).get("cited_by")),
             "dupes_folded": sum(len((c.metadata or {}).get("also_in", [])) for c in res.chunks)}
        rows.append(m)
        per_q.append({"question_id": q.question_id, **{k: round(v, 3) for k, v in m.items()},
                      "retrieved": ";".join(f"{c.chunk_id}={c.score:.3f}" for c in res.chunks)})
        print(f"[{i}/{len(qs)}] {q.question_id}  hit@5={m['hit@5']:.0f}  hit@ctx={m['hit@ctx']:.0f}  "
              f"recall@ctx={m['recall@ctx']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
        stages = res.stages

    n = len(rows)
    avg = lambda key: sum(x[key] for x in rows) / n  # noqa: E731
    rc = s.raw["retrieval"]
    summary = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": a.tag,
               "n_questions": n, "hit@5": round(avg("hit@5"), 3), "recall@5": round(avg("recall@5"), 3),
               "mrr@5": round(avg("mrr@5"), 3), "hit@ctx": round(avg("hit@ctx"), 3),
               "recall@ctx": round(avg("recall@ctx"), 3), "avg_passages": round(avg("passages"), 2),
               "avg_laws_added": round(avg("laws_added"), 2), "avg_dupes_folded": round(avg("dupes_folded"), 2),
               "seconds_per_question": round((time.time() - t0) / n, 1),
               "stages": " ".join(k for k, v in stages.items() if v == "on"),
               "settings": f"pool={rc.get('candidate_pool')} top_n={(rc.get('rerank') or {}).get('top_n')} "
                           f"dedupe_sim={(rc.get('dedupe') or {}).get('min_similarity')} "
                           f"cite_max_add={(rc.get('cite_lane') or {}).get('max_add')}"}

    out = ROOT / "reports" / "context_compare.csv"
    out.parent.mkdir(exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(summary)
    pq = ROOT / "reports" / "context_per_question.csv"
    with pq.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q[0]))
        w.writeheader()
        w.writerows(per_q)

    print("\n" + "  ".join(f"{k}={summary[k]}" for k in COLUMNS[2:12]))
    print(f"stages: {summary['stages']}\n-> {out.relative_to(ROOT)} (one row added)\n-> {pq.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
