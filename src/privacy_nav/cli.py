"""Command-line interface. Owner: Member 4 (index commands: Member 1).

  python -m privacy_nav.cli --build-index          # parse policies, embed, store in Chroma
  python -m privacy_nav.cli                         # interactive chat (new session)
  python -m privacy_nav.cli --session demo          # resume a saved session
  python -m privacy_nav.cli --script inputs.txt     # run one message per line, non-interactive
  python -m privacy_nav.cli --debug                 # also print intent, resolved query and top hits

In chat: /state shows the stored conversation state, /sources the last
citations, /quit exits.
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import get_settings
from .retriever import IndexNotBuilt, build_index


def _print_turn(r, debug: bool) -> None:
    print(f"\nNavigator> {r.answer}\n")
    if debug:
        print(f"  [intent={r.intent} followup={r.followup} scope={r.scope} gen={r.generator or '-'} "
              f"{r.latency_ms} ms]")
        if r.resolved_query:
            print(f"  [resolved query] {r.resolved_query}")
        for h in r.hits[:3]:
            print(f"  [hit] {h['citation']:<12} score={h['score']:.3f} dense={h['dense']:.3f} lex={h['lexical']:.3f}")
        if r.validation:
            print(f"  [validation] {r.validation}")
        print()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P45 Data Privacy Policy Navigator")
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--session")
    ap.add_argument("--script")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args(argv)
    s = get_settings()

    if a.build_index:
        print(json.dumps(build_index(s), indent=1))
        return 0

    from .orchestrator import Navigator
    try:
        nav = Navigator(s)
    except IndexNotBuilt as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    sid = a.session or nav.new_session()
    print(f"P45 Data Privacy Policy Navigator | session={sid} | embedder={nav.retriever.manifest['embedder']} "
          f"| store={nav.retriever.manifest['store']} | generator={nav.generator.name}")
    print("Ask about retention, consent, cookies, sharing or rights. /state /sources /quit\n")

    if a.script:
        with open(a.script, encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith("#"):
                    continue
                print(f"You> {line}")
                _print_turn(nav.handle(sid, line), a.debug)
        return 0

    while True:
        try:
            msg = input("You> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd = msg.strip().lower()
        if cmd in ("/quit", "/exit"):
            break
        if cmd == "/state":
            print(json.dumps(nav.state(sid).snapshot(), indent=1))
            continue
        if cmd == "/sources":
            print(nav.state(sid).last_citations)
            continue
        _print_turn(nav.handle(sid, msg), a.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
