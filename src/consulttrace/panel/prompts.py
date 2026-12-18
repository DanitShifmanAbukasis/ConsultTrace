"""Generate the five judge prompts of the AI judge panel from one shared core, and their SHA-256 list.

Sources (prompts/panel/)
  core.md          the shared prompt: task, blindness rules, output format; placeholders {{ROLE_PARAGRAPH}},
                   {{GUIDELINES}} and {{GUIDELINES_SHA256}}
  roles.md         the five role paragraphs, one per heading "## <judge id>: <role title>"
  deliberation.md  instructions of the deliberation rounds (shared by all judges; not generated)
  docs/annotation_guidelines.md is inserted verbatim (only trailing newlines are trimmed)
Outputs (prompts/panel/)
  judge_<id>.md    one prompt per judge; the five files differ only in the role paragraph (checked on every build)
  SHA256SUMS       SHA-256 of core.md, roles.md, deliberation.md, the five judge prompts and the guidelines
                   (check by hand: cd prompts/panel && shasum -a 256 -c SHA256SUMS)

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.prompts            # (re)generate
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.prompts --check    # exit 1 if a file is not current
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from consulttrace.panel.common import FILES, JUDGES, ROLE_TITLES, ROOT, PanelError, sha256_bytes

PLACEHOLDER = re.compile(r"\{\{[A-Z_0-9]+\}\}")
ROLE_HEADING = re.compile(r"^## ([a-z_]+): (.+?)\s*$")


def parse_roles(text: str) -> dict[str, str]:
    """{judge id: role paragraph} from roles.md; ids and titles must match JUDGES and ROLE_TITLES, in that order."""
    roles: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        m = ROLE_HEADING.match(line)
        if m:
            jid, title = m.groups()
            if jid in roles:
                raise PanelError(f"roles.md: judge {jid!r} appears twice")
            if ROLE_TITLES.get(jid) != title:
                raise PanelError(f"roles.md: heading {line!r} does not match {jid!r}: {ROLE_TITLES.get(jid)!r}")
            roles[jid], current = [], jid
        elif line.startswith("#"):
            current = None
        elif current:
            roles[current].append(line)
    if tuple(roles) != JUDGES:
        raise PanelError(f"roles.md: judges {list(roles)} differ from {list(JUDGES)} (same ids, same order)")
    out = {}
    for jid, lines in roles.items():
        para = "\n".join(lines).strip()
        if not para or f"Your judge id is `{jid}`" not in para:
            raise PanelError(f"roles.md: the paragraph of {jid!r} is empty or does not state 'Your judge id is `{jid}`'")
        out[jid] = para
    return out


def render(core: str, role_paragraph: str, guidelines: str) -> str:
    if PLACEHOLDER.search(role_paragraph) or PLACEHOLDER.search(guidelines):
        raise PanelError("a placeholder ({{...}}) occurs inside a role paragraph or the guidelines")
    for ph in ("{{ROLE_PARAGRAPH}}", "{{GUIDELINES}}", "{{GUIDELINES_SHA256}}"):
        if core.count(ph) != 1:
            raise PanelError(f"core.md must contain {ph} exactly once")
    text = (core.replace("{{GUIDELINES_SHA256}}", sha256_bytes(guidelines.encode("utf-8")))
            .replace("{{ROLE_PARAGRAPH}}", role_paragraph).replace("{{GUIDELINES}}", guidelines.rstrip("\n")))
    left = PLACEHOLDER.findall(text)
    if left:
        raise PanelError(f"unreplaced placeholders: {sorted(set(left))}")
    return text


def build(root: Path = ROOT) -> dict[Path, bytes]:
    """{path: content} of the five judge prompts and SHA256SUMS (nothing is written)."""
    d = Path(root) / FILES["prompts"]
    guide_path = Path(root) / FILES["guidelines"]
    for p in (d / "core.md", d / "roles.md", d / "deliberation.md", guide_path):
        if not p.exists():
            raise PanelError(f"{p} not found")
    core = (d / "core.md").read_text(encoding="utf-8")
    guidelines = guide_path.read_text(encoding="utf-8")
    roles = parse_roles((d / "roles.md").read_text(encoding="utf-8"))
    files = {d / f"judge_{jid}.md": render(core, para, guidelines).encode("utf-8") for jid, para in roles.items()}
    # the five prompts must be identical once the role paragraph is taken out
    stripped = {p.name: data.decode("utf-8").replace(roles[p.stem[len("judge_"):]], "{{ROLE_PARAGRAPH}}")
                for p, data in files.items()}
    if len(set(stripped.values())) != 1:
        raise PanelError("the judge prompts differ outside the role paragraph")
    sums = {"core.md": (d / "core.md").read_bytes(), "roles.md": (d / "roles.md").read_bytes(),
            "deliberation.md": (d / "deliberation.md").read_bytes(),
            **{p.name: data for p, data in files.items()},
            f"../../{FILES['guidelines']}": guide_path.read_bytes()}
    files[d / "SHA256SUMS"] = "".join(f"{sha256_bytes(data)}  {name}\n" for name, data in sorted(sums.items())).encode()
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify the generated files instead of writing them")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        files = build(a.root)
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    stale = [p for p, data in files.items() if not p.exists() or p.read_bytes() != data]
    if a.check:
        for p in stale:
            print(f"NOT CURRENT {p.relative_to(a.root.resolve()) if p.is_relative_to(a.root.resolve()) else p}")
        print("prompts are current" if not stale else f"{len(stale)} files are not current: run "
              "python -m consulttrace.panel.prompts")
        return 1 if stale else 0
    for p in stale:
        p.write_bytes(files[p])
    for p, data in files.items():
        print(f"{'wrote' if p in stale else 'unchanged'} {p.name} ({len(data):,} bytes, sha256 {sha256_bytes(data)[:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
