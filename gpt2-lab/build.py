#!/usr/bin/env python3
"""Assemble index.html from template.html + data.json + src/sim.js.

python3 build.py            -> index.html (links the files in ../shared)
python3 build.py --inline   -> index.inline.html (shared files inlined, a single standalone file)
"""
import pathlib
import sys

here = pathlib.Path(__file__).parent
read = lambda p: p.read_text(encoding="utf-8")
inline = "--inline" in sys.argv
if inline:
    theme = f"<style>\n{read(here.parent / 'shared/theme.css')}\n</style>"
    ui = "\n".join(f"<script>\n{read(here.parent / 'shared' / js)}\n</script>" for js in ("ui.js", "charts.js"))
else:
    theme = '<link rel="stylesheet" href="../shared/theme.css">'
    ui = '<script src="../shared/ui.js"></script>\n<script src="../shared/charts.js"></script>'
out = read(here / "template.html")
for mark, text in (("<!--__THEME__-->", theme), ("<!--__UI__-->", ui), ("/*__DATA__*/", read(here / "data.json").strip()), ("/*__SIM__*/", read(here / "src/sim.js"))):
    assert out.count(mark) == 1, mark
    out = out.replace(mark, text)
target = "index.inline.html" if inline else "index.html"
(here / target).write_text(out, encoding="utf-8")
print("wrote", here / target, len(out), "bytes")
