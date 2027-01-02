"""Assemble index.html from template.html + data.json + pitch.json.

python3 build.py            -> index.html (links the files in ../shared)
python3 build.py --inline   -> index.inline.html (theme + ui.js inlined, standalone file)
"""
import json
import pathlib
import sys

here = pathlib.Path(__file__).parent
tpl = (here / "template.html").read_text(encoding="utf-8")
payload = json.loads((here / "data.json").read_text(encoding="utf-8"))
rows_json = json.dumps(payload["rows"], ensure_ascii=False, separators=(",", ":"))
pitch_json = (here / "pitch.json").read_text(encoding="utf-8").strip()   # from extract_pitch.py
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
    .replace("/*__ROWS__*/", rows_json)
    .replace("/*__PITCH__*/", pitch_json)
)
target = "index.inline.html" if inline else "index.html"
(here / target).write_text(out, encoding="utf-8")
print("wrote", target, len(out), "bytes,", len(payload["rows"]), "rows")
