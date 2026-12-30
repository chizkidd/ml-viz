/* ml-viz shared UI helpers: persisted theme, accessible tabs with #hash deep-linking, links that
   carry the open tab's settings (#tab?slider=5&choice=b), reduced-motion check, and touch/hover/focus SVG tooltips. */
(function (root) {
  'use strict';
  var THEME_KEY = 'ml-viz-theme';

  function getSavedTheme() {
    try { return localStorage.getItem(THEME_KEY); } catch (_) { return null; }
  }
  function saveTheme(t) {
    try { localStorage.setItem(THEME_KEY, t); } catch (_) {}
  }
  function systemTheme() {
    return root.matchMedia && root.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  function currentTheme() {
    return document.documentElement.getAttribute('data-theme') || getSavedTheme() || systemTheme();
  }
  function applyTheme(t, persist) {
    document.documentElement.setAttribute('data-theme', t);
    if (persist) saveTheme(t);
    var btn = document.getElementById('themeBtn');
    if (btn) {
      btn.setAttribute('aria-pressed', String(t === 'dark'));
      btn.title = t === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      btn.setAttribute('aria-label', btn.title);
      btn.textContent = t === 'dark' ? 'Theme: dark' : 'Theme: light';
    }
  }

  // Apply persisted theme immediately to avoid flash across pages.
  var initial = getSavedTheme();
  if (initial === 'dark' || initial === 'light') {
    document.documentElement.setAttribute('data-theme', initial);
  }

  function initTheme(btnId) {
    var btn = document.getElementById(btnId || 'themeBtn');
    if (!btn) return;
    applyTheme(currentTheme(), false);
    btn.onclick = function () {
      applyTheme(currentTheme() === 'dark' ? 'light' : 'dark', true);
    };
  }

  /* ---------- Links that carry the settings of the open tab ----------
     Saved without any work in the page: sliders, drop-downs, and .seg button rows (by data-v), all by element id.
     Values that live in a script, such as a random seed, are added with
       mlViz.keep('buttonId', () => seed, (v) => { seed = v; redraw(); })
     Add data-nolink to a playback position, or to text such as a run time that differs on every visit. Typed text is never put in a link.
     Element ids are therefore part of old links: renaming one makes old links skip that setting. */
  var kept = {};
  function keep(id, get, set) {
    kept[id] = { get: get, set: set, number: typeof get() === 'number' };
  }
  function linkControls(panel) {
    return Array.prototype.filter.call(panel.querySelectorAll('[id]'), function (el) {
      if (el.hasAttribute('data-nolink')) return false;
      return kept[el.id] || el.tagName === 'SELECT' || (el.tagName === 'INPUT' && /^(range|checkbox)$/.test(el.type)) || el.classList.contains('seg');
    });
  }
  function readControl(el) {
    if (kept[el.id]) return String(kept[el.id].get());
    if (el.type === 'checkbox') return el.checked ? '1' : '0';
    if (!el.classList.contains('seg')) return el.value;
    var on = el.querySelector('button[data-v][aria-pressed="true"]');
    return on ? 'v' + on.dataset.v : '';                             // 'v' keeps an empty choice apart from no choice
  }
  function writeControl(el, v) {
    if (kept[el.id]) {
      if (!kept[el.id].number) kept[el.id].set(v);
      else if (/^\d{1,9}$/.test(v)) kept[el.id].set(Number(v));
      return;
    }
    if (el.classList.contains('seg')) {
      var b = Array.prototype.find.call(el.querySelectorAll('button[data-v]'), function (x) { return 'v' + x.dataset.v === v; });
      if (b) b.click();
      return;
    }
    if (el.type === 'checkbox') el.checked = v === '1';
    else if (el.tagName === 'SELECT') {
      if (!Array.prototype.some.call(el.options, function (o) { return o.value === v; })) return;
      el.value = v;
    } else if (v.trim() && isFinite(v)) el.value = v;                 // the browser keeps it inside the slider's range
    else return;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }
  function readPanel(panel) {
    var q = new URLSearchParams();
    linkControls(panel).forEach(function (el) { var v = readControl(el); if (v !== '') q.set(el.id, v); });
    return q.toString();
  }
  function writePanel(panel, query) {
    var q = new URLSearchParams(query);
    // One control can move another (a preset moves sliders), so go round again until everything matches.
    for (var round = 0, moved = true; moved && round < 3; round++) {
      moved = false;
      linkControls(panel).forEach(function (el) {
        if (q.has(el.id) && readControl(el) !== q.get(el.id)) { moved = true; writeControl(el, q.get(el.id)); }
      });
    }
  }
  function textFields(panel) {
    return Array.prototype.map.call(panel.querySelectorAll('textarea, input[type="text"]'), function (e) { return e.value; }).join('\n');
  }
  function copyText(text) {
    var old = function () {
      var t = document.createElement('textarea'), ok = false;
      t.value = text;
      t.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
      document.body.appendChild(t);
      t.select();
      try { ok = document.execCommand('copy'); } catch (_) {}
      document.body.removeChild(t);
      return ok;
    };
    if (!root.navigator.clipboard) return Promise.resolve(old());
    return root.navigator.clipboard.writeText(text).then(function () { return true; }, old);
  }

  function initTabs(opts) {
    opts = opts || {};
    var tablist = document.getElementById(opts.tablistId || 'tabs');
    if (!tablist) return null;
    var tabs = Array.prototype.slice.call(tablist.querySelectorAll('.tab[role="tab"]'));
    var slugs = opts.slugs || {};
    var slugToPanel = {};
    tabs.forEach(function (b) {
      var pid = b.dataset.p;
      if (!b.id) b.id = 'tab-' + pid;
      b.setAttribute('aria-controls', pid);
      var panel = document.getElementById(pid);
      if (panel) {
        panel.setAttribute('role', 'tabpanel');
        panel.setAttribute('aria-labelledby', b.id);
      }
      var slug = slugs[pid] || pid;
      slugToPanel[slug] = pid;
      slugToPanel[pid] = pid;
    });

    var current = null, start = {}, typedText = {}, ready = false, timer = null;
    function hashFor(pid) {
      var q = readPanel(document.getElementById(pid));
      return '#' + (slugs[pid] || pid) + (q === start[pid] ? '' : '?' + q);
    }
    function writeHash() {
      clearTimeout(timer);
      var h = hashFor(current);
      // Safari throws when the address changes too often; the next change catches up.
      if (h !== root.location.hash) try { root.history.replaceState(null, '', h); } catch (_) {}
    }
    // What a tab looks like before the reader touches it. Taken once, after the page has built its controls.
    function remember(pid) {
      if (pid in start) return;
      start[pid] = readPanel(document.getElementById(pid));
    }

    function activate(pid, updateHash, focusTab) {
      var target = tabs.find(function (b) { return b.dataset.p === pid; }) || tabs[0];
      if (!target) return;
      pid = target.dataset.p;
      tabs.forEach(function (b) {
        var on = b === target;
        b.setAttribute('aria-selected', String(on));
        b.setAttribute('tabindex', on ? '0' : '-1');
        var panel = document.getElementById(b.dataset.p);
        if (panel) panel.hidden = !on;
      });
      if (focusTab) target.focus();
      current = pid;
      if (opts.onSelect) opts.onSelect(pid);
      if (ready) remember(pid);
      if (updateHash) writeHash();
    }

    tabs.forEach(function (b) {
      b.onclick = function () { activate(b.dataset.p, true, false); };
    });

    tablist.addEventListener('keydown', function (e) {
      var idx = tabs.indexOf(document.activeElement);
      if (idx < 0) return;
      var next = null;
      if (e.key === 'ArrowRight') next = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = tabs.length - 1;
      if (next !== null) {
        e.preventDefault();
        activate(tabs[next].dataset.p, true, true);
      }
    });

    function fromHash() {
      var h = (root.location.hash || '').replace(/^#/, '').trim();
      if (h.indexOf('tab=') === 0) h = h.slice(4);
      return slugToPanel[h.split('?')[0]] || null;
    }
    function hashQuery() {
      var h = root.location.hash, i = h.indexOf('?');
      return i < 0 ? '' : h.slice(i + 1);
    }

    root.addEventListener('hashchange', function () {
      var pid = fromHash();
      if (!pid) return;
      // A link with settings describes a fresh page, so start from one.
      if (hashQuery()) root.location.reload();
      else activate(pid, false, false);
    });

    function changed(e) {
      if (!ready || !document.getElementById(current).contains(e.target)) return;
      if (e.type === 'input' && e.target.matches('textarea, input[type="text"]')) typedText[current] = textFields(document.getElementById(current));
      clearTimeout(timer);
      timer = setTimeout(writeHash, 250);
    }
    ['input', 'change', 'click'].forEach(function (type) { document.addEventListener(type, changed); });

    var themeBtn = document.getElementById('themeBtn');
    if (themeBtn) {
      var copy = document.createElement('button'), back = null;
      copy.className = 'btn';
      copy.id = 'copyLink';
      copy.type = 'button';
      copy.textContent = 'Copy link';
      copy.title = 'Copy a link to this tab with its current settings';
      copy.setAttribute('aria-live', 'polite');
      copy.onclick = function () {
        writeHash();
        var typed = textFields(document.getElementById(current)) === typedText[current];
        copyText(root.location.href.split('#')[0] + hashFor(current)).then(function (ok) {
          copy.textContent = !ok ? 'Copy it from the address bar' : typed ? 'Copied, without your text' : 'Copied';
          copy.dataset.done = ok && !typed ? 'ok' : 'note';          // a plain success shows as a tick
          clearTimeout(back);
          back = setTimeout(function () { copy.textContent = 'Copy link'; delete copy.dataset.done; }, 2500);
        });
      };
      var pair = document.createElement('span');                     // stays on one line when the bar wraps
      pair.className = 'pair';
      themeBtn.parentNode.insertBefore(pair, themeBtn);
      pair.append(copy, themeBtn);
    }

    activate(fromHash() || (tabs.find(function (b) { return b.getAttribute('aria-selected') === 'true'; }) || tabs[0]).dataset.p, false, false);
    // Some pages wire their controls after this call, so settings wait until the whole page has run.
    function restore() {
      ready = true;
      remember(current);
      if (hashQuery()) writePanel(document.getElementById(current), hashQuery());
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', restore);
    else restore();
    return { activate: activate, link: function () { return hashFor(current); } };
  }

  function reducedMotion() {
    return Boolean(root.matchMedia && root.matchMedia('(prefers-reduced-motion: reduce)').matches);
  }

  /* ---------- Delegated hover/touch/focus tooltips for svg.chart ---------- */
  var tipEl = null, activeTarget = null;
  function ensureTip() {
    if (tipEl || !document.body) return tipEl;
    tipEl = document.createElement('div');
    tipEl.className = 'viz-tip';
    tipEl.setAttribute('role', 'tooltip');
    document.body.appendChild(tipEl);
    return tipEl;
  }
  function extractTip(el) {
    if (!el || !el.closest) return null;
    var svg = el.closest('svg.chart');
    if (!svg) return null;
    var cur = el;
    while (cur && cur !== svg) {
      if (cur.dataset && cur.dataset.tip) return { node: cur, text: cur.dataset.tip };
      var title = null;
      if (cur.children) {
        for (var i = 0; i < cur.children.length; i++) {
          if (cur.children[i].tagName && cur.children[i].tagName.toLowerCase() === 'title') {
            title = cur.children[i];
            break;
          }
        }
      }
      if (title && title.textContent) {
        var txt = title.textContent.trim();
        cur.setAttribute('data-tip', txt);
        if (!cur.getAttribute('aria-label')) cur.setAttribute('aria-label', txt);
        title.parentNode.removeChild(title);
        return { node: cur, text: txt };
      }
      cur = cur.parentNode;
    }
    return null;
  }
  function placeTip(x, y) {
    if (!tipEl) return;
    var pad = 12, w = tipEl.offsetWidth || 160, h = tipEl.offsetHeight || 36;
    var left = x + 12, top = y - h - 12;
    if (left + w + pad > root.innerWidth) left = Math.max(pad, x - w - 12);
    if (top < pad) top = Math.min(root.innerHeight - h - pad, y + 18);
    tipEl.style.left = Math.round(left) + 'px';
    tipEl.style.top = Math.round(top) + 'px';
  }
  function showTip(node, text, x, y) {
    var el = ensureTip();
    if (!el) return;
    activeTarget = node;
    el.textContent = text;
    el.classList.add('show');
    placeTip(x, y);
  }
  function hideTip() {
    activeTarget = null;
    if (tipEl) tipEl.classList.remove('show');
  }

  var tipBound = false;
  function initTooltips() {
    if (tipBound || typeof document === 'undefined') return;
    tipBound = true;
    document.addEventListener('pointerover', function (e) {
      if (e.pointerType === 'touch') return;
      var hit = extractTip(e.target);
      if (hit) showTip(hit.node, hit.text, e.clientX, e.clientY);
    });
    document.addEventListener('pointermove', function (e) {
      if (e.pointerType === 'touch' || !activeTarget) return;
      var hit = extractTip(e.target);
      if (hit) showTip(hit.node, hit.text, e.clientX, e.clientY);
      else hideTip();
    });
    document.addEventListener('pointerout', function (e) {
      if (!activeTarget) return;
      if (!e.relatedTarget || !activeTarget.contains(e.relatedTarget)) hideTip();
    });
    document.addEventListener('pointerdown', function (e) {
      var hit = extractTip(e.target);
      if (hit) showTip(hit.node, hit.text, e.clientX, e.clientY);
      else hideTip();
    });
    document.addEventListener('focusin', function (e) {
      var hit = extractTip(e.target);
      if (hit) {
        var r = hit.node.getBoundingClientRect();
        showTip(hit.node, hit.text, r.left + r.width / 2, r.top);
      }
    });
    document.addEventListener('focusout', hideTip);
    root.addEventListener('scroll', hideTip, { passive: true });
  }

  /* ---------- Play, pause and stop icons follow the button's words, so pages only set the text ---------- */
  function initPlayIcons() {
    Array.prototype.forEach.call(document.querySelectorAll('.btn'), function (b) {
      var mark = function () {
        var m = /^(play|replay|pause|stop)\b/i.exec(b.textContent.trim());
        if (m) b.dataset.icon = m[1].toLowerCase().replace('replay', 'play');
      };
      mark();
      if (b.dataset.icon) new MutationObserver(mark).observe(b, { childList: true, characterData: true, subtree: true });
    });
  }
  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initPlayIcons);
    else initPlayIcons();
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initTooltips);
    else initTooltips();
  }

  root.mlViz = {
    initTheme: initTheme,
    initTabs: initTabs,
    keep: keep,
    reducedMotion: reducedMotion,
    initTooltips: initTooltips
  };
})(typeof window !== 'undefined' ? window : globalThis);
