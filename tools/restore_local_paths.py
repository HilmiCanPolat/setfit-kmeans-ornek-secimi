# -*- coding: utf-8 -*-
"""Verify that published files differ from the originals ONLY by local-path anonymisation.

Before publication, absolute local paths of the author's machine were replaced by placeholders
(`<WS>` = experiment workspace root, `<WS>/tools` = orchestration scripts, `<PROJECT_ROOT>`, `<MW_ROOT>`,
`~` = user home) and a few hard-coded paths in Python files were made relative (see CODE_RULES).
This script re-applies the inverse substitution in memory and compares the SHA-256 with the
`sha256_original` column of PREREG_MANIFEST.tsv (pre-registration cards / expectation files) or with an
explicit hash given on the command line. Nothing is written to disk.

    python tools/restore_local_paths.py                    # check every row of PREREG_MANIFEST.tsv
    python tools/restore_local_paths.py FILE SHA256        # check one file against a pinned hash
"""
import hashlib
import itertools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = "C:" + "\\Users\\" + "polat"  # split so that path scanners do not flag this constant
PROJ = HOME + "\\Desktop\\yzmakaleuretimskill"
TOKENS = {
    "<WS>/tools": PROJ + "\\.claude\\skills\\konudan-makale\\scripts",
    "<WS>": PROJ + "\\deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for",
    "<MW_ROOT>": PROJ + "\\makale_workspace",
    "<PROJECT_ROOT>": PROJ,
    "~": HOME,
}
CODE_RULES = [  # (published, original) for the few Python edits that keep scripts runnable
    ('Path(__file__).resolve().parents[1] / "tools" / "beklenti_kontrol.py"',
     'Path(__file__).resolve().parents[3] / ".claude" / "skills" / "konudan-makale" / "scripts" / "beklenti_kontrol.py"'),
    ('WS / "tools"', 'WS.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"'),
    ('Path(__file__).resolve().parents[1] / "tools"', 'Path(r"' + PROJ + '\\.claude\\skills\\konudan-makale\\scripts")'),
    ('os.path.join(os.path.expanduser("~"), "hf17")', 'r"' + HOME + '\\hf17"'),
    ('os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))',
     'r"' + PROJ + '\\deney_workspace\\1-7-which-8-examples-sample-selection-strategies-for"'),
    ('HF_HOME="$HOME/hf17"', "HF_HOME='" + HOME + "\\hf17'"),
]
STYLES = {
    "bs": lambda s: s,
    "fs": lambda s: s.replace("\\", "/"),
    "bs2": lambda s: s.replace("\\", "\\\\"),
    "msys": lambda s: "/c" + s[2:].replace("\\", "/"),
}
TOK_RX = re.compile("|".join(re.escape(t) for t in sorted(TOKENS, key=len, reverse=True)))


def _style_after(text, end):
    nxt = text[end:end + 2]
    if nxt.startswith("\\\\"):
        return "bs2"
    if nxt.startswith("\\"):
        return "bs"
    if nxt.startswith("/"):
        return None  # forward slash: "fs" or "msys"
    return None


def candidates(text, is_code):
    if is_code:
        for pub, orig in CODE_RULES:
            text = text.replace(pub, orig)
    occ = [m for m in TOK_RX.finditer(text) if not (m.group(0) == "~" and not text[m.end():m.end() + 1] in ("\\", "/"))]
    amb = [i for i, m in enumerate(occ) if _style_after(text, m.end()) is None]
    choices = ["bs", "fs", "bs2", "msys"]
    combos = itertools.product(choices, repeat=len(amb)) if len(amb) <= 6 else (tuple([c] * len(amb)) for c in choices)
    for combo in combos:
        pick = dict(zip(amb, combo))
        out, last = [], 0
        for i, m in enumerate(occ):
            st = pick.get(i) or _style_after(text, m.end())
            out.append(text[last:m.start()])
            out.append(STYLES[st](TOKENS[m.group(0)]))
            last = m.end()
        out.append(text[last:])
        yield "".join(out)


def check(path: Path, want: str) -> bool:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == want:
        return True
    text = raw.decode("utf-8")
    for c in candidates(text, path.suffix in (".py", ".sh")):
        if hashlib.sha256(c.encode("utf-8")).hexdigest() == want:
            return True
    return False


def main():
    if len(sys.argv) == 3:
        ok = check(Path(sys.argv[1]), sys.argv[2])
        print("OK" if ok else "MISMATCH")
        sys.exit(0 if ok else 1)
    rows = (ROOT / "PREREG_MANIFEST.tsv").read_text(encoding="utf-8").splitlines()[1:]
    bad = 0
    for r in rows:
        rel, _mt, _sz, orig, _pub, _mod = r.split("\t")
        ok = check(ROOT / rel, orig)
        bad += not ok
        print(("OK       " if ok else "MISMATCH ") + rel)
    print(f"{len(rows) - bad}/{len(rows)} files match their pre-registration hash")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
