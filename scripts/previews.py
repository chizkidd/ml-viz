"""Draw the picture shown when a page is shared (shared/previews/<page>.png, 1200 by 630), using a real chart from that page.

Usage: python3 scripts/previews.py [folder ...]     (all pages and the home page when none are named)
       then python3 scripts/site.py, which links the pictures from the pages
Needs: the same Playwright install as scripts/browser_check.py

Each page's "preview" in scripts/site.json is [tab, element to photograph, one line of text, steps to do first ...].
A step is a button to press ("#next"), or a slider to set ("#speed=5").
Run it again when that chart or line changes. Fonts differ between computers, so CI does not redraw the pictures.
"""
import base64
import html
import io
import json
import pathlib
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

from browser_check import launch

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE = json.loads((ROOT / "scripts/site.json").read_text(encoding="utf-8"))
OUT = ROOT / "shared/previews"
CARD = """<!doctype html><meta charset="utf-8"><style>
* { box-sizing: border-box; } body { margin: 0; width: 1200px; height: 630px; background: #f6f4ef; color: #1d1c1a; font-family: system-ui, "Segoe UI", Roboto, Arial, sans-serif;
  padding: 40px 48px 30px; display: grid; gap: 22px; grid-template: auto minmax(0, 1fr) auto / minmax(0, 1fr); }
body.side { grid-template: minmax(0, 1fr) auto / 430px minmax(0, 1fr); gap: 22px 36px; }
h1 { font-size: 54px; line-height: 1.08; letter-spacing: -.02em; margin: 0 0 10px; } p { font-size: 27px; line-height: 1.35; margin: 0; color: #6b675f; }
.side header { align-self: center; } .side h1 { font-size: 60px; margin-bottom: 18px; } .side footer { grid-column: 1 / -1; }
.pic { background: #fff; border: 1px solid #ddd8cc; border-radius: 16px; padding: 18px; display: flex; align-items: center; justify-content: center; min-height: 0; min-width: 0; }
.pic img { max-width: 100%%; max-height: 100%%; width: 100%%; height: 100%%; object-fit: contain; } .tiles { display: flex; gap: 16px; min-height: 0; }
.tiles .pic { padding: 12px; } footer { font-size: 22px; color: #6b675f; }</style>
<body class="%s"><header><h1>%s</h1><p>%s</p></header>%s<footer>chizkidd.github.io/ml-viz</footer>"""


def photo(b, page):
    tab, sel, _, *press = SITE["pages"][page]["preview"]
    g = b.new_page(viewport={"width": 1100, "height": 1000}, color_scheme="light", reduced_motion="reduce", device_scale_factor=2)
    g.goto((ROOT / page / "index.html").as_uri())
    g.click(f'.tab[data-p="{tab}"]')
    for s in press:
        target, _, value = s.partition("=")
        if value:
            g.eval_on_selector(target, "(e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }", value)
        else:
            g.click(target)
    g.wait_for_timeout(300)
    png = g.locator(sel).first.screenshot()
    g.close()
    return png


def card(b, name, title, line, pics):
    tag = lambda p: f'<div class="pic"><img src="data:image/png;base64,{base64.b64encode(p).decode()}"></div>'
    w, h = Image.open(io.BytesIO(pics[0])).size
    side = len(pics) == 1 and w / h < 1.75
    shapes = [Image.open(io.BytesIO(p)).size for p in pics]
    tiles = "".join(f'<div style="flex:{w / h:.3f} 1 0;display:grid;min-width:0">{tag(p)}</div>' for p, (w, h) in zip(pics, shapes))
    body = tag(pics[0]) if len(pics) == 1 else f'<div class="tiles">{tiles}</div>'
    g = b.new_page(viewport={"width": 1200, "height": 630})
    g.set_content(CARD % ("side" if side else "", html.escape(title), html.escape(line), body))
    im = Image.open(io.BytesIO(g.screenshot())).convert("RGB")
    g.close()
    assert im.size == (1200, 630)
    # 256 colours keep the files small; photos and gradients still look right with dithering
    im.quantize(256, dither=Image.Dither.FLOYDSTEINBERG).save(OUT / f"{name}.png", optimize=True)
    print(f"{name}: {(OUT / f'{name}.png').stat().st_size // 1024} KB")


def main(names):
    OUT.mkdir(exist_ok=True)
    home = SITE["home"]["preview"]
    names = names or ["home", *SITE["pages"]]
    with sync_playwright() as p:
        b = launch(p)
        for n in names:
            if n == "home":
                card(b, "home", "ml-viz", home[0], [photo(b, x) for x in home[1:]])
            else:
                card(b, n, SITE["pages"][n]["title"], SITE["pages"][n]["preview"][2], [photo(b, n)])
        b.close()


if __name__ == "__main__":
    main(sys.argv[1:])
