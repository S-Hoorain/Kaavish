"""Idea B, step 1: list which statute sections each judgment chunk cites. Read-only.

    python scripts/find_citations.py

Writes:
    data/processed/<variant>/citations.json   chunk_id -> statute unit ids it cites (only sections we have)
    reports/citations_check.csv              one row per citation, to check by eye
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.config import get_settings  # noqa: E402
from rag.retrieval.citations import dominant_act, find_citations  # noqa: E402


def main() -> int:
    s = get_settings()
    chunks = [json.loads(l) for l in s.chunks_path.open(encoding="utf-8") if l.strip()]
    units = {u for c in chunks if c["doc_type"] in ("act", "ordinance") for u in (c.get("unit_ids") or [])}

    by_doc = defaultdict(list)
    for c in chunks:
        if c["doc_type"] == "judgment":
            by_doc[c["doc_id"]].append(c)

    links: dict[str, list[str]] = {}
    rows, counts = [], Counter()
    for doc_id, cs in by_doc.items():
        default = dominant_act([c["text"] for c in cs])
        for c in cs:
            found = []
            for x in find_citations(c["text"], default):
                uid = f"{x['act']}:{x['section']}" if x["act"] else None
                ok = uid in units
                rows.append({"chunk_id": c["chunk_id"], "cited_text": x["match"], "unit_id": uid or "",
                             "act_guessed": "yes" if x["inferred_act"] else "", "in_our_database": "yes" if ok else "no"})
                if ok and uid not in found:
                    found.append(uid)
                    counts[uid] += 1
            if found:
                links[c["chunk_id"]] = found

    out = s.processed_dir / "citations.json"
    out.write_text(json.dumps(links, indent=1), encoding="utf-8")
    rep = ROOT / "reports" / "citations_check.csv"
    rep.parent.mkdir(exist_ok=True)
    with rep.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["chunk_id"])
        w.writeheader()
        w.writerows(rows)

    docs = {cid.split(":")[0] for cid in links}
    print(f"judgments: {len(by_doc)}  citing at least one section we have: {len(docs)}")
    print(f"chunks with links: {len(links)}  citations found: {len(rows)}  "
          f"not in our database: {sum(r['in_our_database'] == 'no' for r in rows)}")
    print("most cited:", ", ".join(f"{u} ({n})" for u, n in counts.most_common(10)))
    print(f"-> {out.relative_to(ROOT)}\n-> {rep.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
