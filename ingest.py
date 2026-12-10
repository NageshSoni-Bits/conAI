"""Document ingestion: parse policy markdown into clause-level chunks.

Owner: Member 1. Each "### x.y Title" section becomes one Clause, which is the
unit we retrieve and cite (e.g. [CPN §6.5]). Clause-level chunking keeps each
citation pointing at one self-contained rule instead of an arbitrary window.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)
H2 = re.compile(r"^##\s+(\d+)\.\s+(.+)$")
H3 = re.compile(r"^###\s+(\d+\.\d+)\s+(.+)$")


@dataclass
class Clause:
    clause_id: str      # e.g. "CPN-6.5"
    doc_id: str         # e.g. "CPN"
    doc_title: str
    section: str        # e.g. "6.5"
    section_title: str  # e.g. "CCTV footage"
    parent_title: str   # e.g. "Retention"
    text: str
    source_file: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_id} §{self.section}]"

    def embed_text(self) -> str:
        """Text used for indexing: the section headings add topical signal. The document
        title is left out because it is shared by every clause and blurs them together."""
        return f"{self.parent_title}. {self.section_title}. {self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_front_matter(raw: str) -> tuple[dict, str]:
    m = FRONT_MATTER.match(raw)
    if not m:
        raise ValueError("policy file is missing its front matter block")
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    for required in ("doc_id", "title"):
        if required not in meta:
            raise ValueError(f"front matter missing '{required}'")
    return meta, raw[m.end():]


def parse_policy(path: Path) -> list[Clause]:
    meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
    clauses: list[Clause] = []
    parent = ""
    current: dict | None = None

    def flush():
        if current and current["lines"]:
            text = " ".join(l.strip() for l in current["lines"] if l.strip())
            clauses.append(Clause(
                clause_id=f"{meta['doc_id']}-{current['section']}",
                doc_id=meta["doc_id"], doc_title=meta["title"],
                section=current["section"], section_title=current["title"],
                parent_title=current["parent"], text=text, source_file=path.name))

    for line in body.splitlines():
        if (m := H2.match(line)):
            flush(); current = None
            parent = m.group(2).strip()
        elif (m := H3.match(line)):
            flush()
            current = {"section": m.group(1), "title": m.group(2).strip(), "parent": parent, "lines": []}
        elif current is not None and not line.startswith("#"):
            current["lines"].append(line)
    flush()
    if not clauses:
        raise ValueError(f"no clauses found in {path.name}")
    return clauses


def load_corpus(policy_dir: Path) -> list[Clause]:
    files = sorted(policy_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no policy .md files in {policy_dir}")
    clauses: list[Clause] = []
    for f in files:
        clauses.extend(parse_policy(f))
    ids = [c.clause_id for c in clauses]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate clause ids: {sorted(dupes)}")
    return clauses


def doc_titles(clauses: list[Clause]) -> dict[str, str]:
    return {c.doc_id: c.doc_title for c in clauses}
