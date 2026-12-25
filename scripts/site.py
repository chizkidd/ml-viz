#!/usr/bin/env python3
"""Write the learning paths, the "Where this came from" box and the share picture tags into every page, from scripts/site.json.

python3 scripts/site.py          -> update the pages (run a page's build.py afterwards; scripts/check.sh does both)
python3 scripts/site.py --check  -> change nothing, fail if a page is out of date

In site.json, {repo@commit:path} links to an exact commit, and {script:..}, {tests:..}, {sim:..} link to this page's own files.
"""
import hashlib
import html
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE = json.loads((ROOT / "scripts/site.json").read_text(encoding="utf-8"))
PAGES, PATHS = SITE["pages"], SITE["paths"]
link = lambda url, text: f'<a href="{url}" target="_blank" rel="noopener">{text}</a>'


def rich(text, page):
    def sub(m):
        body = m[1]
        if pin := re.fullmatch(r"([\w-]+)@([0-9a-f]{7,40}):(.+)", body):
            repo, sha, path = pin.groups()
            return link(f"https://github.com/chizkidd/{repo}/tree/{sha}/{path}", f'{repo} at <span class="mono">{sha}</span>')
        kind, _, rest = body.partition(":")
        if kind == "url":
            label, url = rest.split("|")
            return link(url, label)
        assert (ROOT / page / rest).is_file(), f"{page}: no file {rest}"
        label = {"script": "The extraction script", "tests": "See the tests.", "sim": f'<span class="mono">{rest}</span>'}[kind]
        return link(f"https://github.com/chizkidd/ml-viz/blob/main/{page}/{rest}", label)

    return re.sub(r"\{([^}]+)\}", sub, html.escape(text, quote=False))


def page_block(page):
    path = next(p for p in PATHS if page in [s[0] for s in p["steps"]])
    ids = [s[0] for s in path["steps"]]
    i = ids.index(page)
    title = lambda p: html.escape(PAGES[p]["title"])
    nav = [f'<span class="where">Path: <b>{html.escape(path["name"])}</b>, {i + 1} of {len(ids)}</span>']
    if i:
        nav.append(f'<a href="../{ids[i - 1]}/">&larr; {title(ids[i - 1])}</a>')
    nav.append(f'<a href="../{ids[i + 1]}/">Next: {title(ids[i + 1])} &rarr;</a>' if i + 1 < len(ids) else '<a href="../#paths">More paths</a>')
    rows = "\n".join(f"      <dt>{k}</dt><dd>{rich(v, page)}</dd>" for k, v in PAGES[page].items() if k not in ("title", "preview"))
    return f'''  <nav class="next" aria-label="Learning path">{" ".join(nav)}</nav>
  <section class="src" aria-labelledby="srcH">
    <h2 id="srcH">Where this came from</h2>
    <dl>
{rows}
    </dl>
  </section>'''


def home_block():
    rows = "\n".join(
        f'    <div class="path"><h3>{html.escape(p["name"])}</h3><ol>'
        + "".join(f'<li><a href="{s}/">{html.escape(PAGES[s]["title"])}</a>: {html.escape(why)}</li>' for s, why in p["steps"])
        + "</ol></div>"
        for p in PATHS
    )
    return f'  <h2 class="all" id="paths">Where to start</h2>\n  <div class="card paths">\n{rows}\n  </div>'


def share_block(name, title):
    f = ROOT / "shared/previews" / f"{name}.png"
    assert f.is_file(), f"no preview for {name}: run python3 scripts/previews.py {name}"
    data = f.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[16:24] == (1200).to_bytes(4, "big") + (630).to_bytes(4, "big"), f"{f.name}: must be a 1200 by 630 PNG"
    # the version changes with the picture, so sites that keep a copy fetch the new one
    url = f"https://chizkidd.github.io/ml-viz/shared/previews/{name}.png?v={hashlib.sha256(data).hexdigest()[:8]}"
    alt = html.escape(f"{title}: {(SITE['home'] if name == 'home' else PAGES[name])['preview'][0 if name == 'home' else 2]}")
    return f'''<meta property="og:image" content="{url}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{alt}">
<meta name="twitter:card" content="summary_large_image">'''


def fill(text, mark, block, f):
    a, b = f"<!--{mark}:start-->", f"<!--{mark}:end-->"
    assert text.count(a) == text.count(b) == 1, f"{f}: needs one {a} and one {b}"
    return text[: text.index(a) + len(a)] + "\n" + block + "\n" + text[text.index(b) :]


def source(page):
    for f in ("template.html", "src/template.html", "index.html"):
        if (ROOT / page / f).is_file():
            return ROOT / page / f


def main(check):
    folders = {p.parent.name for p in ROOT.glob("*/index.html")} | {p.parent.name for p in ROOT.glob("*/template.html")}
    steps = [s[0] for p in PATHS for s in p["steps"]]
    home = (ROOT / "index.html").read_text(encoding="utf-8")
    assert folders == set(PAGES), f"pages and site.json differ: {sorted(folders ^ set(PAGES))}"
    assert sorted(steps) == sorted(PAGES), "every page must be on exactly one path"
    assert all(home.count(f'class="card vcard" href="{p}/"') == 1 for p in PAGES), "every page needs one card on the home page"
    stale = []
    jobs = [(ROOT / "index.html", home_block(), share_block("home", "ml-viz"))]
    jobs += [(source(p), page_block(p), share_block(p, PAGES[p]["title"])) for p in PAGES]
    for f, block, share in jobs:
        old = f.read_text(encoding="utf-8")
        new = fill(fill(old, "site", block, f), "share", share, f)
        if new != old:
            stale.append(str(f.relative_to(ROOT)))
            if not check:
                f.write_text(new, encoding="utf-8")
    if check and stale:
        sys.exit("out of date, run python3 scripts/site.py: " + ", ".join(stale))
    print(f"site: {len(PAGES)} pages, {len(PATHS)} paths, {len(stale)} updated")


if __name__ == "__main__":
    main("--check" in sys.argv[1:])
