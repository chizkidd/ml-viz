"""Open every page in headless Chrome, press every control, and fail on anything a reader would see as broken.

Usage: python3 scripts/browser_check.py [folder ...] [--self-test]
Needs:  python3 -m pip install playwright==1.66.1 && python3 -m playwright install chromium
        (an installed Google Chrome is used when Playwright's own browser is missing)

Each page is opened at desktop width in light and dark mode and at phone width. On every tab the script presses each
button, picks each select option and moves each slider to its ends, then looks for:
  error      uncaught exceptions, console errors, missing files
  text       NaN, undefined, Infinity or [object Object] in visible text or chart coordinates
             (put data-check-ok on an element that shows one of these on purpose)
  overflow   sideways scrolling of the whole page
  clipped    controls or button rows cut off by their container
  overlap    two chart labels drawn on top of each other, or a label outside its chart
  link       a copied link that does not bring back the same settings, charts and text. For this, every setting on a
             tab is changed once, and the link is opened in a new page
"""
import concurrent.futures as cf, multiprocessing, os, pathlib, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODES = {"light": (1180, "light"), "dark": (1180, "dark"), "phone": (390, "light")}
SHARES = 4  # the tabs of a page are split over this many jobs, so one slow page does not hold up the rest

# Runs in the page. Returns a list of [kind, message] for what is visible now.
INSPECT = r"""() => {
  const out = [], seen = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const bad = /\bNaN\b|\bundefined\b|\bInfinity\b|\[object Object\]/;
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = walk.nextNode());) {
    const e = n.parentElement;
    if (bad.test(n.data) && !e.closest('script, style, title, [data-check-ok]') && seen(e)) { out.push(['text', n.data.trim().slice(0, 120)]); break; }
  }
  const de = document.documentElement;
  if (de.scrollWidth > de.clientWidth + 1) out.push(['overflow', `page is ${de.scrollWidth - de.clientWidth}px too wide`]);
  document.querySelectorAll('.seg, .btn, .tab').forEach((e) => {
    if (seen(e) && getComputedStyle(e).overflowX !== 'visible' && getComputedStyle(e).overflowX !== 'auto' && e.scrollWidth > e.clientWidth + 1)
      out.push(['clipped', `${e.id || e.className}: "${e.innerText.replace(/\s+/g, ' ').slice(0, 60)}"`]);
  });
  document.querySelectorAll('svg').forEach((svg) => {
    if (!seen(svg)) return;
    const now = svg.clientWidth + svg.innerHTML;                      // unchanged since the last look: already judged
    if (svg.__last === now) return;
    svg.__last = now;
    const name = svg.id || svg.getAttribute('aria-label') || 'svg', box = svg.getBoundingClientRect();
    for (const e of svg.querySelectorAll('*')) {
      const a = [...e.attributes].find((x) => /^(x|y|x1|x2|y1|y2|cx|cy|r|width|height|d|points|transform)$/.test(x.name) && /NaN|undefined|Infinity/.test(x.value));
      if (a) { out.push(['text', `#${name}: <${e.tagName}> ${a.name}="${a.value.slice(0, 40)}"`]); break; }
    }
    const t = [...svg.querySelectorAll('text')].filter((e) => seen(e) && e.textContent.trim() && getComputedStyle(e).opacity !== '0' && !(e.getAttribute('transform') || '').includes('rotate'))
      .map((e) => ({ s: e.textContent.trim(), r: e.getBoundingClientRect() }));
    const k = box.width / (svg.viewBox.baseVal.width || box.width), tol = 2.5 * k;
    t.forEach(({ s, r }) => { if (r.left < box.left - tol || r.right > box.right + tol) out.push(['overlap', `#${name}: "${s}" runs outside the chart`]); });
    for (let i = 0; i < t.length; i++) for (let j = i + 1; j < t.length; j++) {
      const a = t[i].r, b = t[j].r, w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (w > tol && h > Math.min(a.height, b.height) * 0.3) { out.push(['overlap', `#${name}: "${t[i].s}" and "${t[j].s}"`]); }
    }
  });
  return out;
}"""

# Presses the controls of the visible panel one at a time. Theme, links and tabs are left alone.
CONTROLS = r"""() => {
  const p = document.querySelector('.panel:not([hidden])') || document.body, on = (e) => e.offsetParent !== null && !e.disabled;
  window.__acts = [];
  p.querySelectorAll('button').forEach((b) => { if (on(b) && b.id !== 'themeBtn' && !b.matches('.tab')) __acts.push([`press "${(b.innerText || b.id).trim().slice(0, 30)}"`, () => b.click()]); });
  p.querySelectorAll('select').forEach((s) => { if (on(s)) { const v = s.value; [...s.options].forEach((o) => __acts.push([`${s.id} = ${o.value}`, () => { s.value = o.value; s.dispatchEvent(new Event('input', { bubbles: true })); s.dispatchEvent(new Event('change', { bubbles: true })); }])); __acts.push([`${s.id} back to ${v}`, () => { s.value = v; s.dispatchEvent(new Event('input', { bubbles: true })); s.dispatchEvent(new Event('change', { bubbles: true })); }]); } });
  p.querySelectorAll('input[type=range]').forEach((s) => { if (on(s)) { const v = s.value; [s.min || '0', s.max || '100', v].forEach((x) => __acts.push([`${s.id} = ${x}`, () => { s.value = x; s.dispatchEvent(new Event('input', { bubbles: true })); s.dispatchEvent(new Event('change', { bubbles: true })); }])); } });
  return __acts.map((a) => a[0]);
}"""


# Changes every setting the link of the visible tab carries, in page order. Returns how many it changed.
CHANGE = r"""() => {
  const p = document.querySelector('.panel:not([hidden])'), fire = (e) => ['input', 'change'].forEach((t) => e.dispatchEvent(new Event(t, { bubbles: true })));
  const query = () => { document.getElementById('copyLink').click(); return new URLSearchParams(location.hash.split('?')[1] || ''); };
  const change = (e) => {
    if (e.tagName === 'SELECT') { e.selectedIndex = e.selectedIndex === e.options.length - 1 ? 0 : e.options.length - 1; fire(e); }
    else if (e.type === 'range') { const v = e.value, lo = +(e.min || 0), hi = +(e.max || 100); e.value = lo + (hi - lo) * .3; if (e.value === v) e.value = lo + (hi - lo) * .7; fire(e); }
    else if (e.tagName === 'BUTTON') e.click();
    else [...e.querySelectorAll('button')].filter((b) => b.getAttribute('aria-pressed') !== 'true').pop()?.click();
  };
  const own = [...p.querySelectorAll('select, input[type=range], .seg')].filter((e) => e.id && !e.hasAttribute('data-nolink'));
  own.forEach(change);
  const extra = [...query().keys()].map((id) => document.getElementById(id)).filter((e) => !own.includes(e));  // seeds and the like
  extra.forEach(change);
  return own.length + extra.length;
}"""

# What the reader sees on the visible tab, apart from run times and the like (data-nolink).
VIEW = r"""() => {
  const p = document.querySelector('.panel:not([hidden])');
  let text = p.innerText;
  p.querySelectorAll('[data-nolink]').forEach((e) => { if (e.innerText) text = text.replace(e.innerText, ''); });
  return { tab: p.id, busy: !!p.querySelector('.progress:not([hidden])'), settings: location.hash.split('?')[1] || '', text, charts: [...p.querySelectorAll('svg')].map((s) => s.innerHTML).join('') };
}"""


def launch(p):
    try:
        return p.chromium.launch()
    except Exception:
        return p.chromium.launch(channel="chrome")


BROWSER = None


def browser():
    """One browser per worker process, closed when the worker ends."""
    global BROWSER
    if BROWSER is None:
        from playwright.sync_api import sync_playwright
        BROWSER = launch(sync_playwright().start())
    return BROWSER


def check(job):
    """Every `of`-th tab of one page in one mode, from tab `share`. Returns [(kind, page, where, message)]."""
    path, mode, press, share, of = job
    found, state = {}, {"at": "load"}
    path = pathlib.Path(path)
    name = path.parent.name if path.parent != ROOT else "home"

    def add(kind, msg):
        found.setdefault((kind, msg), state["at"])

    width, scheme = MODES[mode]
    ctx = browser().new_context(viewport={"width": width, "height": 900}, color_scheme=scheme, reduced_motion="reduce")
    g = ctx.new_page()
    g.on("pageerror", lambda e: add("error", str(e).split("\n")[0][:160]))
    g.on("console", lambda m: add("error", m.text[:160]) if m.type == "error" else None)
    g.on("requestfailed", lambda r: add("error", f"could not load {r.url[-80:]}") if r.url.startswith("file:") and r.resource_type != "media" else None)
    g.goto(path.as_uri())
    look = lambda: [add(k, m) for k, m in g.evaluate(INSPECT)]
    tabs = g.eval_on_selector_all('.tab[role="tab"]', "t => t.map(x => x.dataset.p)") or [None]
    for t in tabs[share::of]:
        state["at"] = f"tab {t}" if t else "page"
        if t:
            g.click(f'.tab[data-p="{t}"]')
        g.wait_for_timeout(120)
        look()
        if press:
            for i, label in enumerate(g.evaluate(CONTROLS)):
                state["at"] = (f"tab {t}, " if t else "") + label
                g.evaluate("(i) => new Promise((ok) => { __acts[i][1](); requestAnimationFrame(() => setTimeout(ok, 0)); })", i)
                look()
    ctx.close()
    return [(k, f"{name} [{mode}]", at, m) for (k, m), at in found.items()]


def check_links(path, share, of):
    """Every `of`-th tab of one page: change all settings, copy the link, open it fresh and compare."""
    path, found = pathlib.Path(path), []
    ctx = browser().new_context(viewport={"width": 1180, "height": 900}, reduced_motion="reduce")

    def view(g):
        last = None
        for _ in range(40):  # some charts are drawn in steps
            now = g.evaluate(VIEW)
            if now == last and not now["busy"]:
                return now
            last = now
            g.wait_for_timeout(150)
        return last

    g = ctx.new_page()
    g.goto(path.as_uri())
    tabs = g.eval_on_selector_all('.tab[role="tab"]', "t => t.map(x => x.dataset.p)")
    for t in tabs[share::of]:
        g.goto("about:blank")
        g.goto(path.as_uri())
        g.click(f'.tab[data-p="{t}"]')
        if not g.evaluate(CHANGE):
            continue
        g.click("#copyLink")
        url, a = g.url, view(g)
        g.goto("about:blank")
        g.goto(url)
        b = view(g)
        g.click("#copyLink")
        b["settings"] = g.evaluate(VIEW)["settings"]
        if not a["settings"]:
            found.append(("link", path.parent.name, f"tab {t}", "the link carries no settings"))
        found += [("link", path.parent.name, f"tab {t}", f"{k} differ after opening the copied link") for k in a if a[k] != b[k]]
    ctx.close()
    return found


def job(j):
    return check_links(*j) if len(j) == 3 else check(j)


def run(jobs):
    """Runs the jobs side by side and drops repeats of one problem on one page."""
    seen = {}
    with cf.ProcessPoolExecutor(min(6, os.cpu_count() or 2), multiprocessing.get_context("spawn")) as ex:
        for r in ex.map(job, jobs):
            for kind, page, at, msg in r:
                seen.setdefault((kind, page, msg), at)
    return [(kind, page, at, msg) for (kind, page, msg), at in seen.items()]


def self_test():
    """Plant one fault of each kind in a small page and make sure each is caught, and that a clean page passes."""
    page = '<!doctype html><meta name="viewport" content="width=device-width"><title>t</title><body>%s</body>'
    clean = '<svg viewBox="0 0 300 60" width="300"><text x="10" y="20">one</text><text x="100" y="20">two</text></svg><button>go</button>'
    faults = {
        "error": "<button onclick=\"throw new Error('boom')\">go</button>",
        "text": '<p id="o">1</p><button onclick="o.textContent = 0 / 0">go</button>',
        "overflow": '<div style="width:3000px">wide</div>',
        "clipped": '<div class="seg" style="width:60px;overflow:hidden;white-space:nowrap">a much longer row of buttons</div>',
        "overlap": '<svg viewBox="0 0 300 60" width="300"><text x="10" y="20">one label</text><text x="20" y="22">another</text></svg>',
    }
    with tempfile.TemporaryDirectory() as d:
        jobs = []
        for kind, body in {"clean": clean, **faults}.items():
            f = pathlib.Path(d) / kind / "index.html"
            f.parent.mkdir()
            f.write_text(page % body, encoding="utf-8")
            jobs.append((str(f), "light", True, 0, 1))
        # Two tabbed pages for the link check: one restores its seed, one shows something the link leaves out.
        ui = (ROOT / "shared/ui.js").as_uri()
        for kind, keep in {"clean-link": "mlViz.keep('b', () => seed, (v) => { seed = v; draw(); });", "link": ""}.items():
            f = pathlib.Path(d) / kind / "index.html"
            f.parent.mkdir()
            f.write_text(page % f'''<button id="themeBtn"></button><div id="tabs"><button class="tab" role="tab" data-p="p1">one</button></div>
<section class="panel" id="p1"><input type="range" id="r"><button class="btn" id="b">New seed</button><p id="o"></p></section>
<script src="{ui}"></script><script>let seed = 1; const draw = () => {{ o.textContent = seed + ' ' + r.value{'' if keep else ' + Math.random()'}; }}; r.oninput = draw; b.onclick = () => {{ seed++; draw(); }};
{keep} draw(); mlViz.initTabs({{ slugs: {{ p1: 'one' }} }});</script>''', encoding="utf-8")
            jobs.append((str(f), 0, 1))
        got = {(where.split()[0], kind) for kind, where, _, _ in run(jobs)}
    want = {(kind, kind) for kind in [*faults, "link"]}
    assert got == want, f"self-test: missed {sorted(want - got)}, false alarms {sorted(got - want)}"
    print("browser check self-test: OK")


def main(args):
    if "--self-test" in args:
        self_test()
        args = [a for a in args if a != "--self-test"]
    paths = [ROOT / a / "index.html" for a in args] or [ROOT / "index.html", *sorted(ROOT.glob("*/index.html"))]
    # Colours do not change what controls do, so the dark pass only opens the tabs.
    jobs = [(str(p), m, True, i, SHARES) for i in range(SHARES) for p in paths for m in ("light", "phone")]
    problems = run(jobs + [(str(p), i, 2) for i in range(2) for p in paths if p.parent != ROOT] + [(str(p), "dark", False, 0, 1) for p in paths])
    for kind, page, at, msg in problems:
        print(f"{kind:9}{page} {at}: {msg}")
    print(f"browser check: {len(paths)} pages, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
