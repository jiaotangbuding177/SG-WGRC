"""Locate literal terms in UTF-8 source paragraphs; retain provenance."""
import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--term", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if any(not term.strip() for term in args.term):
        parser.error("terms must contain visible characters")
    if args.out.resolve() in {path.resolve() for path in args.files}:
        parser.error("choose an output distinct from every input")
    terms = list(dict.fromkeys(args.term))
    reports, observed = [], set()
    for source in args.files:
        paragraphs = re.split(r"\n\s*\n", source.read_text(encoding="utf-8-sig").strip())
        rows = []
        for number, paragraph in enumerate(paragraphs, 1):
            found = [term for term in terms if term in paragraph]
            if found:
                rows.append({"paragraph": number, "matched": found, "text": paragraph})
                observed.update(found)
        reports.append({"source": str(source), "hits": rows})
    report = {"sources": reports, "not_found": [term for term in terms if term not in observed]}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
