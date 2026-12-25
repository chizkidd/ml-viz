#!/usr/bin/env python3
"""Assemble index.html from template.html + data.json + src/sim.js.

python3 build.py            -> index.html (links ../shared/theme.css and ../shared/ui.js)
python3 build.py --inline   -> index.inline.html (theme + ui.js inlined, a single standalone file)
"""
import pathlib
import sys

here = pathlib.Path(__file__).parent
read = lambda p: p.read_text(encoding="utf-8")
inline = "--inline" in sys.argv
if inline:
    theme = f"<style>\n{read(here.parent / 'shared/theme.css')}\n</style>"
    ui = f"<script>\n{read(here.parent / 'shared/ui.js')}\n</script>"
else:
    theme = '<link rel="stylesheet" href="../shared/theme.css">'
    ui = '<script src="../shared/ui.js"></script>'
out = read(here / "template.html")
for mark, text in (("<!--__THEME__-->", theme), ("<!--__UI__-->", ui), ("/*__DATA__*/", read(here / "data.json").strip()), ("/*__SIM__*/", read(here / "src/sim.js"))):
    assert out.count(mark) == 1, mark
    out = out.replace(mark, text)
target = "index.inline.html" if inline else "index.html"
(here / target).write_text(out, encoding="utf-8")
print("wrote", here / target, len(out), "bytes")
