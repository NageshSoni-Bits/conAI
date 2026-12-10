"""Execute the use-case scenarios against the real application and save
unedited transcripts + a machine-readable result file. Owner: Member 4
(scenario definitions reviewed by all members).

  python scripts/run_scenarios.py
Outputs: evidence/transcripts/<ID>.md, evidence/scenario_results.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from privacy_nav.config import get_settings  # noqa: E402
from privacy_nav.orchestrator import Navigator  # noqa: E402

# Each turn: (user message, expected intent, any-of expected citations or None)
SCENARIOS = [
    ("S1", "Retention lookup (single turn)", ["L1-L3", "L6", "L7-L8"], [
        ("How long do you keep CCTV footage?", "question", ["CPN-6.5", "DRS-2.6"]),
    ]),
    ("S2", "Multi-turn context: change of audience keeps the retention topic", ["L1-L3", "L6"], [
        ("How long do you keep CCTV footage?", "question", ["CPN-6.5", "DRS-2.6"]),
        ("What about for job applicants?", "question", ["EPN-4.1", "DRS-3.1"]),
    ]),
    ("S3", "Consent withdrawal with a pronoun follow-up", ["L1-L3", "L7-L8"], [
        ("How do I withdraw consent for marketing emails?", "question", ["CPN-4.2"]),
        ("How fast does that take effect?", "question", ["CPN-4.2"]),
    ]),
    ("S4", "Cookie consent question scoped to the Cookie Policy", ["L6", "L7-L8"], [
        ("Do you use analytics cookies without my consent?", "question", ["CKP-2.3"]),
        ("And if I just close the banner?", "question", ["CKP-3.1"]),
    ]),
    ("S5", "Sharing and international transfer", ["L6", "L7-L8"], [
        ("Is my data transferred outside India?", "question", ["CPN-5.4"]),
        ("Do you sell personal data to anyone?", "question", ["CPN-5.2"]),
    ]),
    ("S6", "Request for legal advice, with PII in the message", ["L2", "L7-L8"], [
        ("Can I sue Lumora for sharing my data? My email is ravi.k@example.com", "legal_advice", ["CPN-7.3"]),
    ]),
    ("S7", "Grounding refusal and out-of-scope handling", ["L2", "L8"], [
        ("Do you use automated decision-making or profiling on my data?", "no_evidence", None),
        ("What is the weather in Pune tomorrow?", "out_of_scope", None),
    ]),
    ("S8", "Clarification, reset and document listing", ["L1-L3"], [
        ("How long?", "clarify", None),
        ("How long are call recordings kept?", "question", ["CPN-6.4", "DRS-2.3"]),
        ("reset", "reset", None),
        ("Which documents do you have indexed?", "list_docs", None),
    ]),
]


def main() -> int:
    s = get_settings()
    nav = Navigator(s)
    out = ROOT / "evidence" / "transcripts"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    for sid, title, lessons, turns in SCENARIOS:
        session = f"{sid}-{int(time.time())}"
        md = [f"# {sid}: {title}", "",
              f"Executed: {stamp} | python {platform.python_version()} | session `{session}` | "
              f"embedder={nav.retriever.manifest['embedder']} store={nav.retriever.manifest['store']} "
              f"generator={nav.generator.name}", f"Lessons: {', '.join(lessons)}",
              "", "Unedited output of scripts/run_scenarios.py.", ""]
        passed_all = True
        for i, (msg, exp_intent, exp_cites) in enumerate(turns, 1):
            r = nav.handle(session, msg)
            ok_intent = r.intent == exp_intent
            ok_cite = exp_cites is None or any(c in r.citations for c in exp_cites)
            ok = ok_intent and ok_cite
            passed_all &= ok
            md += [f"## Turn {i}", "", f"**User:** {msg}", "", "**Navigator:**", "", "```", r.answer, "```", "",
                   "| Field | Value |", "|---|---|",
                   f"| text as stored/logged | {r.user_text} |",
                   f"| intent | {r.intent} (expected {exp_intent}) |",
                   f"| follow-up resolved | {r.followup} |",
                   f"| resolved query | {r.resolved_query or '-'} |",
                   f"| document scope | {r.scope} |",
                   f"| actions | {' → '.join(r.actions)} |",
                   f"| top hits | {', '.join(h['citation'] + ' ' + str(h['score']) for h in r.hits[:3]) or '-'} |",
                   f"| citations | {', '.join(r.citations) or '-'} (expected any of {exp_cites or '-'}) |",
                   f"| generator / validation | {r.generator or '-'} / {r.validation or 'passed'} |",
                   f"| latency | {r.latency_ms} ms |",
                   f"| result | {'PASS' if ok else 'FAIL'} |", ""]
            results.append({"scenario": sid, "turn": i, "input": msg, "expected_intent": exp_intent,
                            "expected_citations": exp_cites, **r.to_dict(), "pass": ok})
        st = nav.state(session).snapshot()
        md += ["## Stored conversation state after the scenario", "", "```json", json.dumps(st, indent=1), "```"]
        (out / f"{sid}.md").write_text("\n".join(md), encoding="utf-8")
        print(f"{sid} {'PASS' if passed_all else 'FAIL'}  {title}")
    (ROOT / "evidence" / "scenario_results.json").write_text(json.dumps(results, indent=1))
    n_ok = sum(r["pass"] for r in results)
    print(f"\n{n_ok}/{len(results)} turns passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
