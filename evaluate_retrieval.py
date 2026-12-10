"""Retrieval evaluation (L6) on data/eval/gold_questions.jsonl. Owner: Member 1.

Reports Hit@1, Hit@3 and MRR for in-domain questions (a hit = any gold clause
retrieved), and the rejection rate for out-of-domain questions (top score
below the grounding threshold), for dense-only, lexical-only and hybrid
scoring. Writes evidence/retrieval_eval.json and .md.

  python scripts/evaluate_retrieval.py            # evaluate configured settings
  python scripts/evaluate_retrieval.py --sweep    # also sweep alpha and threshold
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from privacy_nav.config import get_settings  # noqa: E402
from privacy_nav.orchestrator import detect_aspect  # noqa: E402
from privacy_nav.retriever import Retriever  # noqa: E402


def evaluate(r: Retriever, rows, alpha: float, thr: float, use_aspect: bool = True) -> dict:
    h1 = h3 = rr = 0.0
    n_in = n_out = rej = false_rej = 0
    misses = []
    for row in rows:
        hits = r.search(row["q"], k=5, alpha=alpha, aspect=detect_aspect(row["q"]) if use_aspect else None)
        top = hits[0].score if hits else 0
        rejected = (top < thr or r.coverage(row["q"]) < r.s.min_coverage
                    or r.support(row["q"], hits) < r.s.min_support)  # same rules as the orchestrator
        if not row["gold"]:
            n_out += 1
            rej += rejected
            continue
        n_in += 1
        false_rej += rejected
        ids = [h.clause.clause_id for h in hits]
        rank = next((i + 1 for i, c in enumerate(ids) if c in row["gold"]), None)
        h1 += rank == 1
        h3 += bool(rank and rank <= 3)
        rr += 1 / rank if rank else 0
        if rank != 1:
            misses.append({"q": row["q"], "gold": row["gold"], "top3": ids[:3], "rank": rank})
    return {"alpha": alpha, "threshold": thr, "n_in_domain": n_in, "n_out_domain": n_out,
            "hit@1": round(h1 / n_in, 3), "hit@3": round(h3 / n_in, 3), "mrr": round(rr / n_in, 3),
            "ood_rejection": round(rej / max(1, n_out), 3),
            "in_domain_false_rejection": round(false_rej / n_in, 3), "misses": misses}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    r = Retriever(s)
    rows = [json.loads(l) for l in (ROOT / "data/eval/gold_questions.jsonl").read_text().splitlines() if l.strip()]
    configs = {"dense_only (alpha=1.0)": 1.0, "lexical_only (alpha=0.0)": 0.0,
               f"hybrid (alpha={s.hybrid_alpha})": s.hybrid_alpha}
    results = {name: evaluate(r, rows, al, s.min_score) for name, al in configs.items()}
    results["hybrid without aspect re-rank"] = evaluate(r, rows, s.hybrid_alpha, s.min_score, use_aspect=False)
    if a.sweep:
        results["sweep"] = [{k: v for k, v in evaluate(r, rows, al, th).items() if k != "misses"}
                            for al in (0.0, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0) for th in (0.2, 0.25, 0.28, 0.32)]
    out = ROOT / "evidence"
    out.mkdir(exist_ok=True)
    (out / "retrieval_eval.json").write_text(json.dumps({"manifest": r.manifest, "results": results}, indent=1))
    lines = ["| Configuration | Hit@1 | Hit@3 | MRR | OOD rejected | In-domain falsely rejected |",
             "|---|---|---|---|---|---|"]
    for name, v in results.items():
        if name == "sweep":
            continue
        lines.append(f"| {name} | {v['hit@1']:.3f} | {v['hit@3']:.3f} | {v['mrr']:.3f} | "
                     f"{v['ood_rejection']:.3f} | {v['in_domain_false_rejection']:.3f} |")
    (out / "retrieval_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    hyb = results[f"hybrid (alpha={s.hybrid_alpha})"]
    print(f"\nHybrid misses at rank 1 ({len(hyb['misses'])}):")
    for m in hyb["misses"]:
        print("  ", m, flush=True)


if __name__ == "__main__":
    main()
