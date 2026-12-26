"""Assemble index.html from src/template.html + data.json + src/sim.js.

python3 build.py            -> index.html (links the files in ../shared)
python3 build.py --inline   -> index.inline.html (shared files inlined, a single standalone file)
"""
import sys, pathlib
here = pathlib.Path(__file__).parent
tpl = (here / "src/template.html").read_text(encoding="utf-8")
data = (here / "data.json").read_text(encoding="utf-8").strip()
sim = (here / "src/sim.js").read_text(encoding="utf-8")
sim = sim[: sim.index("if (typeof module")]  # drop the node-only export
inline = "--inline" in sys.argv
if inline:
    theme = (here.parent / "shared/theme.css").read_text(encoding="utf-8")
    theme_tag = f"<style>\n{theme}\n</style>"
    ui_tag = "\n".join(f"<script>\n{(here.parent / 'shared' / js).read_text(encoding='utf-8')}\n</script>" for js in ("ui.js", "charts.js"))
else:
    theme_tag = '<link rel="stylesheet" href="../shared/theme.css">'
    ui_tag = '<script src="../shared/ui.js"></script>\n<script src="../shared/charts.js"></script>'
out = (
    tpl.replace("<!--__THEME__-->", theme_tag)
    .replace("<!--__UI__-->", ui_tag)
    .replace("/*__DATA__*/", data)
    .replace("/*__SIM__*/", sim)
)
target = "index.inline.html" if inline else "index.html"
(here / target).write_text(out, encoding="utf-8")
print("wrote", target, len(out), "bytes")
