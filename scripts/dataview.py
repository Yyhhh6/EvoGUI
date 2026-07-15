#!/usr/bin/env python3
"""EvoGUI dataview server (single file).

Start:
    python scripts/dataview.py
    # Or:
    uvicorn scripts.dataview:app --host 0.0.0.0 --port 8000

Remote access (local browser -> remote server):
    ssh -L 8000:localhost:8000 your-dev-pod
    # Then open http://localhost:8000 in a browser.

Dependencies: fastapi, uvicorn, pillow (listed in requirements.txt).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

# ─────────────────────────── Paths ───────────────────────────

ROOT = Path(__file__).resolve().parent.parent
HOME_WS = Path(os.getenv("EVOGUI_DATA_ROOT", str(ROOT / "data")))

RAW_DIR = HOME_WS / "raw" / "mind2web"
SHOT_DIR = HOME_WS / "screenshots" / "mind2web"
# WebLINX raw + per-demo screenshots subtree (added when we merged in the
# McGill-NLP WebLINX ICML'24 dump). Loader pulls trajectories from here
# whenever the directory exists, see ``load_trajectories``.
WEBLINX_RAW_DIR = HOME_WS / "raw" / "weblinx"
WEBLINX_DEMOS_DIR = WEBLINX_RAW_DIR / "demonstrations"
TASK_DIRS = {
    "ordering": HOME_WS / "tasks" / "ordering",
    "action_prediction": HOME_WS / "tasks" / "action_prediction",
    "transition": HOME_WS / "tasks" / "transition",
}
# Whitelist for /image — only paths under these prefixes are served. We
# include the WebLINX demonstrations root so screenshots like
# ``…/raw/weblinx/demonstrations/<demo>/screenshots/screenshot-X-Y.png``
# are servable without opening up the rest of the filesystem.
SAFE_IMAGE_ROOTS = [SHOT_DIR.resolve()]
if WEBLINX_DEMOS_DIR.exists():
    SAFE_IMAGE_ROOTS.append(WEBLINX_DEMOS_DIR.resolve())

# Available task splits, surfaced in the top-nav switcher. The first entry is
# the default. We auto-detect what's on disk per task and union across tasks.
def _discover_splits() -> list[str]:
    seen: dict[str, None] = {}  # ordered set
    for tdir in TASK_DIRS.values():
        if not tdir.exists():
            continue
        for p in tdir.glob("*.jsonl"):
            # Strip ".pairwise" / ".one_of_n" suffixes so the split name is
            # task-agnostic (the loader recombines variants).
            stem = p.stem
            for suf in (".pairwise", ".one_of_n"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            seen.setdefault(stem, None)
    # Prefer the paper-facing benchmark name, then any exploratory splits.
    preferred = [s for s in ("evogui_bench", "dev", "test") if s in seen]
    others = [s for s in seen if s not in preferred]
    return preferred + sorted(others)


SPLITS = _discover_splits() or ["dev"]
DEFAULT_SPLIT = os.getenv("DATAVIEW_DEFAULT_SPLIT", SPLITS[0])

# ─────────────────────────── App + caches ───────────────────────────

app = FastAPI(title="EvoGUI Dataview")

_traj_cache: list | None = None
_traj_by_ann: dict = {}
_task_cache: dict = {}
_stats_cache: dict = {}  # keyed by split name now (since per-task stats vary)


def load_trajectories() -> list:
    """Load trajectories once and cache them. Pulls Mind2Web *and* WebLINX
    when both raw dirs are present, so trajectory-browse pages work for
    both sources and the `/traj/<id>` route can resolve `wlx::<demo>` ids."""
    global _traj_cache, _traj_by_ann
    if _traj_cache is not None:
        return _traj_cache
    sys.path.insert(0, str(ROOT))
    from src.data import load_trajectories as _load

    trajs: list = []
    # Mind2Web (metadata_only: PNGs already on disk from a prior full
    # build_tasks run; 5+ minutes -> ~10 seconds).
    if RAW_DIR.exists():
        try:
            trajs.extend(_load(
                "mind2web",
                raw_dir=str(RAW_DIR),
                screenshot_dir=str(SHOT_DIR),
                metadata_only=True,
            ))
        except Exception as e:
            print(f"[dataview] mind2web load failed: {e}")

    # WebLINX (small overhead: just reads replay.json per demo).
    if WEBLINX_RAW_DIR.exists() and WEBLINX_DEMOS_DIR.exists():
        try:
            trajs.extend(_load(
                "weblinx",
                raw_dir=str(WEBLINX_RAW_DIR),
                metadata_only=True,
            ))
        except Exception as e:
            print(f"[dataview] weblinx load failed: {e}")

    _traj_cache = trajs
    _traj_by_ann = {t.traj_id: t for t in trajs}
    return trajs


def load_task(task: str, split: str = DEFAULT_SPLIT) -> list[dict]:
    if task not in TASK_DIRS:
        raise HTTPException(404, f"unknown task: {task}")
    key = (task, split)
    if key in _task_cache:
        return _task_cache[key]
    tdir = TASK_DIRS[task]
    candidates = (
        [tdir / f"{split}.pairwise.jsonl", tdir / f"{split}.one_of_n.jsonl"]
        if task == "transition"
        else [tdir / f"{split}.jsonl"]
    )
    recs: list[dict] = []
    for p in candidates:
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line:
                    d = json.loads(line)
                    d["__file"] = p.name
                    recs.append(d)
    _task_cache[key] = recs
    return recs


def _valid_split(s: str) -> str:
    """Normalize a split name from a URL query, falling back to DEFAULT_SPLIT
    when the requested name doesn't exist on disk to avoid raising 500s on
    typos."""
    return s if s in SPLITS else DEFAULT_SPLIT


# ─────────────────────────── HTML helpers ───────────────────────────

CSS = """
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,system-ui,'Helvetica Neue',sans-serif;
     background:#0e1014;color:#e7e9ee;line-height:1.45}
a{color:#7cc4ff;text-decoration:none}
a:hover{text-decoration:underline}
.nav{background:#161922;border-bottom:1px solid #232733;padding:10px 20px;
     display:flex;align-items:center;gap:18px;position:sticky;top:0;z-index:10}
.nav .brand{font-weight:600;color:#fff;margin-right:8px}
.nav a{color:#a5acba;padding:6px 10px;border-radius:6px}
.nav a.active{background:#252a36;color:#fff}
.container{max-width:1480px;margin:0 auto;padding:18px 20px}
.stats{display:flex;gap:14px;margin-bottom:16px;flex-wrap:wrap}
.stat{background:#161922;padding:10px 14px;border-radius:8px;border:1px solid #232733}
.stat .k{color:#8b94a3;font-size:11px;text-transform:uppercase;letter-spacing:.5px}
.stat .v{color:#fff;font-size:18px;font-weight:600}
form.filters{display:flex;gap:8px;margin-bottom:16px;flex-wrap:wrap}
form.filters input,form.filters select{
    background:#161922;border:1px solid #232733;color:#e7e9ee;
    padding:8px 10px;border-radius:6px;font-size:14px}
form.filters button{background:#3578e5;color:#fff;border:none;padding:8px 14px;
    border-radius:6px;cursor:pointer;font-weight:500}
.list{display:grid;gap:8px}
.row{background:#161922;border:1px solid #232733;padding:12px 16px;border-radius:8px;
     display:grid;grid-template-columns:200px 140px 80px 1fr;gap:14px;align-items:center}
.row .id{font-family:'SF Mono',Menlo,monospace;font-size:13px;color:#cdd2dc}
.row .domain{color:#8b94a3;font-size:12px}
.row .meta{color:#8b94a3;font-size:12px}
.row .desc{color:#cdd2dc;font-size:13px;
     overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pager{margin:18px 0;display:flex;gap:8px;justify-content:center}
.pager a,.pager span{padding:6px 12px;background:#161922;border-radius:6px;
    border:1px solid #232733;font-size:13px}
.pager .cur{background:#3578e5;color:#fff;border-color:#3578e5}
.card{background:#161922;border:1px solid #232733;border-radius:10px;
      padding:16px;margin-bottom:14px}
.card h3{margin:0 0 8px;font-size:14px;color:#a5acba;text-transform:uppercase;
     letter-spacing:.5px}
.kv{display:grid;grid-template-columns:140px 1fr;gap:6px 12px;font-size:13px}
.kv .k{color:#8b94a3}
.kv .v{color:#e7e9ee;word-break:break-word}
.timeline{display:flex;flex-direction:column;gap:16px;margin-top:14px}
.tl-step{display:grid;grid-template-columns:minmax(340px,42%) 1fr;gap:18px;
     background:#161922;border:1px solid #232733;border-radius:12px;padding:14px}
.tl-step img{display:block;width:100%;height:100%;max-height:560px;object-fit:contain;
     background:#10141d;border-radius:8px;border:1px solid #232733;cursor:zoom-in;
     box-shadow:0 6px 24px #00000045;transition:transform .16s ease, box-shadow .16s ease}
.tl-step img:hover{transform:translateY(-1px);box-shadow:0 10px 28px #00000066}
.tl-info .badge{display:inline-block;padding:3px 8px;border-radius:4px;font-size:11px;
     background:#1f3158;color:#7cc4ff;margin-right:6px;font-weight:600;text-transform:uppercase}
.tl-info .badge.value{background:#1f4133;color:#7cf2af}
.tl-info .desc{color:#cdd2dc;font-size:13px;margin-top:8px}
.cands{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
.cand{background:#161922;border:1px solid #232733;border-radius:12px;padding:12px;
     position:relative;overflow:hidden;box-shadow:0 8px 20px #00000024;
     transition:transform .16s ease, box-shadow .16s ease}
.cand:hover{transform:translateY(-2px);box-shadow:0 14px 28px #00000045}
.cand.pos{border-color:#3a8a4f;box-shadow:0 0 0 1px #3a8a4f55}
.cand.neg{border-color:#664;border-color:#7a5b2f;box-shadow:0 0 0 1px #7a5b2f44}
.cand img{display:block;width:100%;height:100%;max-height:460px;object-fit:contain;
     background:#10141d;border-radius:8px;border:1px solid #232733;cursor:zoom-in}
.cand .label{position:absolute;top:8px;left:8px;background:#000a;color:#fff;
     padding:3px 8px;border-radius:4px;font-size:12px;font-weight:600}
.cand .kind{position:absolute;top:8px;right:8px;background:#000a;color:#7cc4ff;
     padding:3px 8px;border-radius:4px;font-size:11px;font-weight:600;
     text-transform:uppercase;letter-spacing:.5px}
.cand.pos .kind{color:#7cf2af}
.empty{padding:40px;text-align:center;color:#8b94a3}
.modal{position:fixed;inset:0;background:#000c;display:none;align-items:center;
     justify-content:center;z-index:100;padding:20px}
.modal.open{display:flex}
.modal img{max-width:100%;max-height:100%;border-radius:6px}
.hero-image{display:block;width:100%;max-width:900px;max-height:600px;object-fit:contain;
     background:#10141d;border-radius:8px;border:1px solid #232733;cursor:zoom-in;
     box-shadow:0 10px 28px #00000055}

/* stats grid + bar chart */
.stats-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));
            gap:14px;margin-bottom:14px}
.bar-row{display:grid;grid-template-columns:90px 1fr;gap:8px;margin:3px 0;
         align-items:center}
.bar-label{color:#a5acba;font-size:12px;text-align:right;
           font-family:'SF Mono',Menlo,monospace;overflow:hidden;
           text-overflow:ellipsis;white-space:nowrap}
.bar-track{background:#232733;border-radius:4px;height:20px;position:relative}
.bar-fill{background:linear-gradient(90deg,#3578e5,#5a9eff);height:100%;
          border-radius:4px;display:flex;align-items:center;
          padding:0 8px;color:#fff;font-size:11px;font-weight:600;
          min-width:32px;white-space:nowrap}
.bar-fill.alt{background:linear-gradient(90deg,#3a8a4f,#5fc77a)}
.bar-fill.warn{background:linear-gradient(90deg,#a87e2a,#d6a544)}
.metric{display:grid;grid-template-columns:auto 1fr;gap:4px 16px;font-size:13px;
        margin:8px 0}
.metric .k{color:#8b94a3}
.metric .v{color:#e7e9ee;font-family:'SF Mono',Menlo,monospace;font-weight:600}
.kvtable{width:100%;font-size:13px;border-collapse:collapse}
.kvtable td{padding:4px 8px;border-bottom:1px solid #232733}
.kvtable td:first-child{color:#8b94a3;width:40%}
.kvtable td:last-child{color:#e7e9ee;font-family:'SF Mono',Menlo,monospace}
@media (max-width:1100px){
  .tl-step{grid-template-columns:1fr}
  .cands{grid-template-columns:1fr}
}
"""


def img_url(path: str) -> str:
    return f"/image?p={quote(path, safe='')}"


def _split_qs(split: str, extra: str = "") -> str:
    """Render the ``?split=…&<extra>`` suffix used when stitching together
    links so we don't drop the user's current split when navigating around
    the UI."""
    qs = f"split={quote(split)}"
    if extra:
        qs = f"{qs}&{extra.lstrip('?&')}"
    return f"?{qs}"


def nav_html(active: str, split: str) -> str:
    items = [
        ("stats", "Stats", "/stats"),
        ("trajectories", "Trajectories", "/trajectories"),
        ("ordering", "T1 Ordering", "/tasks/ordering"),
        ("action_prediction", "T2 Action", "/tasks/action_prediction"),
        ("transition", "T3 Transition", "/tasks/transition"),
    ]
    parts = ['<div class="nav"><div class="brand">EvoGUI</div>']
    for key, label, href in items:
        cls = "active" if active == key else ""
        # Carry split as a query string. Trajectories / Stats pages are not
        # split-scoped per-se but the task pages are; we still keep `split`
        # on every link so it survives navigation.
        parts.append(f'<a class="{cls}" href="{href}{_split_qs(split)}">{label}</a>')
    # Right-aligned split switcher
    opts = []
    for s in SPLITS:
        sel = "selected" if s == split else ""
        opts.append(f'<option value="{html_escape(s)}" {sel}>{html_escape(s)}</option>')
    parts.append(
        '<div style="flex:1"></div>'
        '<form method="get" style="margin:0">'
        '<label style="color:#8b94a3;font-size:12px;margin-right:6px">split</label>'
        f'<select name="split" onchange="this.form.submit()" '
        f'style="background:#161922;border:1px solid #232733;color:#e7e9ee;'
        f'padding:4px 8px;border-radius:6px;font-size:13px">{"".join(opts)}</select>'
        '</form>'
    )
    parts.append("</div>")
    return "".join(parts)


def page(title: str, active: str, body: str, split: str = DEFAULT_SPLIT) -> HTMLResponse:
    html = f"""<!DOCTYPE html><html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} - EvoGUI Dataview</title>
<style>{CSS}</style></head><body>
{nav_html(active, split)}
<div class="container">{body}</div>
<div id="zoom" class="modal" onclick="this.classList.remove('open')"><img id="zimg"></div>
<script>
document.addEventListener('click', e => {{
  if (e.target.tagName === 'IMG' && e.target.dataset.zoom) {{
    document.getElementById('zimg').src = e.target.src;
    document.getElementById('zoom').classList.add('open');
  }}
}});
document.addEventListener('keydown', e => {{
  if (e.key === 'Escape') document.getElementById('zoom').classList.remove('open');
}});
</script>
</body></html>"""
    return HTMLResponse(html)


def html_escape(s: Any) -> str:
    s = "" if s is None else str(s)
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


def pager_html(total: int, page_n: int, per: int, base_url: str) -> str:
    n_pages = max(1, (total + per - 1) // per)
    if n_pages <= 1:
        return ""
    out = ['<div class="pager">']
    if page_n > 1:
        out.append(f'<a href="{base_url}page_num={page_n-1}">‹ prev</a>')
    span = 3
    pages = sorted({1, n_pages, *range(max(1, page_n - span), min(n_pages, page_n + span) + 1)})
    last = 0
    for p in pages:
        if last and p > last + 1:
            out.append('<span>…</span>')
        cls = "cur" if p == page_n else ""
        out.append(f'<a class="{cls}" href="{base_url}page_num={p}">{p}</a>')
        last = p
    if page_n < n_pages:
        out.append(f'<a href="{base_url}page_num={page_n+1}">next ›</a>')
    out.append("</div>")
    return "".join(out)


# ─────────────────────────── Stats ───────────────────────────

def compute_stats(split: str = DEFAULT_SPLIT) -> dict:
    """Aggregate dataset + per-task statistics. Cached per split."""
    global _stats_cache
    if split in _stats_cache:
        return _stats_cache[split]

    from collections import Counter
    from PIL import Image

    trajs = load_trajectories()  # metadata_only, includes mind2web + weblinx
    n_traj = len(trajs)
    lengths = [t.length for t in trajs]
    n_steps = sum(lengths)
    n_screens = sum(t.length + 1 for t in trajs)

    # Per-source trajectory counts (so the new "WebLINX integrated" story
    # is visible at a glance in the top stats card).
    sources_traj: Counter = Counter(t.source for t in trajs)

    # Action distribution
    actions = Counter()
    raw_actions = Counter()
    value_required = 0
    value_lens_chars: list[int] = []
    value_lens_words: list[int] = []
    type_values: Counter = Counter()
    select_values: Counter = Counter()

    for t in trajs:
        for s in t.steps:
            actions[s.action] += 1
            raw_actions[(s.raw_action or "?").upper()] += 1
            if s.action in ("type", "select"):
                v = (s.action_args or {}).get("value") or ""
                v = v.strip() if isinstance(v, str) else ""
                if v:
                    value_required += 1
                    value_lens_chars.append(len(v))
                    value_lens_words.append(len(v.split()))
                    if s.action == "type":
                        type_values[v[:40]] += 1
                    else:
                        select_values[v[:40]] += 1

    # Image resolution sweep — reads only PNG header (cheap).
    sizes: Counter = Counter()
    bytes_total = 0
    for t in trajs:
        for sp in t.screens:
            if "MISSING" in sp:
                continue
            try:
                p = Path(sp)
                bytes_total += p.stat().st_size
                with Image.open(p) as img:
                    sizes[img.size] += 1
            except Exception:
                pass

    # Domain distribution
    domains: Counter = Counter(t.domain or "?" for t in trajs)

    # Length histogram (sorted)
    length_hist = Counter(lengths)

    # Per-task instance stats (now for the requested split). We also surface
    # the per-task source mix so it's obvious which task got how much WebLINX.
    task_stats: dict[str, dict] = {}
    for task in ["ordering", "action_prediction", "transition"]:
        recs = load_task(task, split)
        info: dict = {"n": len(recs)}
        info["source_mix"] = dict(Counter(r.get("source") or "?" for r in recs))
        if task == "ordering":
            info["k_dist"] = dict(Counter(r.get("k") for r in recs))
        elif task == "action_prediction":
            info["action_dist"] = dict(Counter(r.get("gold_action") for r in recs))
            info["value_required_n"] = sum(1 for r in recs if r.get("value_required"))
        elif task == "transition":
            info["variant_dist"] = dict(Counter(r.get("variant") for r in recs))
            info["neg_kind_dist"] = dict(Counter(r.get("neg_kind") for r in recs))
        task_stats[task] = info

    def _summary(xs: list[int]) -> dict:
        if not xs:
            return {"min": 0, "max": 0, "mean": 0, "median": 0, "n": 0}
        xs_sorted = sorted(xs)
        n = len(xs_sorted)
        return {
            "min": xs_sorted[0],
            "max": xs_sorted[-1],
            "mean": sum(xs_sorted) / n,
            "median": xs_sorted[n // 2],
            "n": n,
        }

    out = {
        "split": split,
        "n_traj": n_traj,
        "n_steps": n_steps,
        "n_screens": n_screens,
        "n_screens_on_disk": sum(sizes.values()),
        "n_images_measured_total": sum(sizes.values()),
        "screens_bytes_total": bytes_total,
        "sources_traj": sources_traj.most_common(),
        "lengths": _summary(lengths),
        "length_hist": sorted(length_hist.items()),
        "actions": actions.most_common(),
        "raw_actions": raw_actions.most_common(),
        "value_required": value_required,
        "value_chars": _summary(value_lens_chars),
        "value_words": _summary(value_lens_words),
        "top_type_values": type_values.most_common(15),
        "top_select_values": select_values.most_common(15),
        "image_sizes": sizes.most_common(20),
        "n_distinct_sizes": len(sizes),
        "domains": domains.most_common(20),
        "n_distinct_domains": len(domains),
        "task_stats": task_stats,
    }
    _stats_cache[split] = out
    return out


def _bar(label: str, count: int, total: int, color: str = "") -> str:
    pct = (100.0 * count / total) if total else 0.0
    width = max(4.0, pct)  # min visible width
    cls = f"bar-fill {color}" if color else "bar-fill"
    pct_text = f"{pct:.1f}%" if total else ""
    return (f'<div class="bar-row">'
            f'<div class="bar-label">{html_escape(label)}</div>'
            f'<div class="bar-track">'
            f'<div class="{cls}" style="width:{width:.1f}%">{count} ({pct_text})</div>'
            f'</div></div>')


def render_stats(s: dict) -> str:
    n_traj = s["n_traj"]
    n_steps = s["n_steps"]

    # Per-source breakdown card — added when we mixed in WebLINX so the
    # top of /stats shows "297 m2w + 239 wlx" at a glance.
    src_cards = "".join(
        f'<div class="stat"><div class="k">{html_escape(name)} traj</div>'
        f'<div class="v">{cnt}</div></div>'
        for name, cnt in s.get("sources_traj", [])
    )

    # ── overview cards
    overview = f"""
<div class="stats">
  <div class="stat"><div class="k">Split</div><div class="v">{html_escape(s.get('split', '?'))}</div></div>
  <div class="stat"><div class="k">Trajectories</div><div class="v">{n_traj}</div></div>
  {src_cards}
  <div class="stat"><div class="k">Steps</div><div class="v">{n_steps}</div></div>
  <div class="stat"><div class="k">Screens</div><div class="v">{s["n_screens"]}</div></div>
  <div class="stat"><div class="k">Domains</div><div class="v">{s["n_distinct_domains"]}</div></div>
  <div class="stat"><div class="k">PNG on disk</div><div class="v">{s["n_screens_on_disk"]}</div></div>
  <div class="stat"><div class="k">PNG total</div><div class="v">{s["screens_bytes_total"]/1e6:.0f} MB</div></div>
</div>
"""

    # ── trajectory length
    L = s["lengths"]
    length_bars = []
    if s["length_hist"]:
        max_count = max(c for _, c in s["length_hist"])
        for k, v in s["length_hist"]:
            pct = 100.0 * v / max_count
            length_bars.append(
                f'<div class="bar-row">'
                f'<div class="bar-label">len={k}</div>'
                f'<div class="bar-track">'
                f'<div class="bar-fill" style="width:{pct:.1f}%">{v}</div>'
                f'</div></div>'
            )

    length_card = f"""<div class="card">
  <h3>Trajectory length</h3>
  <div class="metric">
    <div class="k">min</div><div class="v">{L['min']}</div>
    <div class="k">median</div><div class="v">{L['median']}</div>
    <div class="k">mean</div><div class="v">{L['mean']:.2f}</div>
    <div class="k">max</div><div class="v">{L['max']}</div>
  </div>
  <div style="margin-top:10px">{"".join(length_bars)}</div>
</div>"""

    # ── action distribution
    total_actions = sum(c for _, c in s["actions"])
    action_bars = "".join(_bar(k, v, total_actions) for k, v in s["actions"])
    raw_action_bars = "".join(
        _bar(k, v, total_actions, "alt") for k, v in s["raw_actions"]
    )
    action_card = f"""<div class="card">
  <h3>Action distribution (canonical)</h3>
  {action_bars}
  <h3 style="margin-top:14px">Raw action (Mind2Web `op` field)</h3>
  {raw_action_bars}
</div>"""

    # ── value distribution for the T2 action+value sub-task
    vc = s["value_chars"]
    vw = s["value_words"]
    type_rows = "".join(
        f'<tr><td>{html_escape(k)}</td><td>{v}</td></tr>'
        for k, v in s["top_type_values"][:10]
    )
    select_rows = "".join(
        f'<tr><td>{html_escape(k)}</td><td>{v}</td></tr>'
        for k, v in s["top_select_values"][:10]
    )
    value_card = f"""<div class="card">
  <h3>T2 value sub-task</h3>
  <div class="metric">
    <div class="k">value-required steps</div><div class="v">{s['value_required']} / {n_steps} ({100*s['value_required']/max(n_steps,1):.1f}%)</div>
    <div class="k">chars  min/median/max</div><div class="v">{vc['min']} / {vc['median']} / {vc['max']}  (mean {vc['mean']:.1f})</div>
    <div class="k">words  min/median/max</div><div class="v">{vw['min']} / {vw['median']} / {vw['max']}  (mean {vw['mean']:.1f})</div>
  </div>
  <div class="stats-grid" style="margin-top:10px">
    <div>
      <h3>Top typed strings</h3>
      <table class="kvtable">{type_rows or '<tr><td colspan=2>(none)</td></tr>'}</table>
    </div>
    <div>
      <h3>Top selected options</h3>
      <table class="kvtable">{select_rows or '<tr><td colspan=2>(none)</td></tr>'}</table>
    </div>
  </div>
</div>"""

    # ── image resolution
    total_imgs = s["n_images_measured_total"]
    res_bars = "".join(
        _bar(f"{w}×{h}", c, total_imgs, "warn")
        for (w, h), c in s["image_sizes"][:10]
    )
    # Aspect ratio summary across all measured images
    ar_min = min((w / h for (w, h), _ in s["image_sizes"] if h), default=0)
    ar_max = max((w / h for (w, h), _ in s["image_sizes"] if h), default=0)
    res_card = f"""<div class="card">
  <h3>Screenshot resolution (top 10 / {s['n_distinct_sizes']} distinct)</h3>
  {res_bars or '<div class="empty">no images on disk</div>'}
  <div class="metric">
    <div class="k">total images measured</div><div class="v">{total_imgs}</div>
    <div class="k">aspect ratio range</div><div class="v">{ar_min:.2f} – {ar_max:.2f}</div>
  </div>
</div>"""

    # ── domain top
    total_dom_traj = sum(c for _, c in s["domains"])
    dom_bars = "".join(
        _bar(d, c, total_dom_traj) for d, c in s["domains"][:15]
    )
    dom_card = f"""<div class="card">
  <h3>Top domains by trajectory count ({s['n_distinct_domains']} distinct)</h3>
  {dom_bars}
</div>"""

    # ── task instance stats
    ts = s["task_stats"]
    ord_k = ts.get("ordering", {}).get("k_dist", {})
    act_d = ts.get("action_prediction", {}).get("action_dist", {})
    act_vr = ts.get("action_prediction", {}).get("value_required_n", 0)
    trn_neg = ts.get("transition", {}).get("neg_kind_dist", {})
    trn_var = ts.get("transition", {}).get("variant_dist", {})

    ord_bars = "".join(_bar(f"k={k}", v, sum(ord_k.values()), "alt")
                        for k, v in sorted(ord_k.items()))
    act_bars = "".join(_bar(k, v, sum(act_d.values()), "alt")
                        for k, v in act_d.items())
    neg_bars = "".join(_bar(k or "?", v, sum(trn_neg.values()), "warn")
                        for k, v in trn_neg.items())
    var_bars = "".join(_bar(k or "?", v, sum(trn_var.values()))
                        for k, v in trn_var.items())

    def _src_mix_html(per_task: dict) -> str:
        if not per_task:
            return ""
        total = sum(per_task.values()) or 1
        bars = "".join(
            _bar(k, v, total) for k, v in sorted(per_task.items(), key=lambda x: -x[1])
        )
        return f'<h3 style="margin-top:8px">source mix</h3>{bars}'

    ord_src = _src_mix_html(ts.get("ordering", {}).get("source_mix", {}))
    act_src = _src_mix_html(ts.get("action_prediction", {}).get("source_mix", {}))
    trn_src = _src_mix_html(ts.get("transition", {}).get("source_mix", {}))

    task_card = f"""<div class="card">
  <h3>Task instances (split = {html_escape(s.get('split','?'))})</h3>
  <div class="stats-grid">
    <div>
      <div class="metric">
        <div class="k">T1 ordering</div><div class="v">{ts.get('ordering',{}).get('n',0)}</div>
      </div>
      {ord_bars}
      {ord_src}
    </div>
    <div>
      <div class="metric">
        <div class="k">T2 action</div><div class="v">{ts.get('action_prediction',{}).get('n',0)}</div>
        <div class="k">value-required</div><div class="v">{act_vr}</div>
      </div>
      {act_bars}
      {act_src}
    </div>
    <div>
      <div class="metric">
        <div class="k">T3 transition</div><div class="v">{ts.get('transition',{}).get('n',0)}</div>
      </div>
      <h3 style="margin-top:8px">variant</h3>
      {var_bars}
      <h3 style="margin-top:8px">neg_kind (primary)</h3>
      {neg_bars}
      {trn_src}
    </div>
  </div>
</div>"""

    return overview + length_card + action_card + value_card + res_card + dom_card + task_card


# ─────────────────────────── Routes ───────────────────────────

@app.get("/")
async def index():
    return RedirectResponse(f"/stats?split={quote(DEFAULT_SPLIT)}")


@app.get("/stats", response_class=HTMLResponse)
async def show_stats(split: str = DEFAULT_SPLIT):
    split = _valid_split(split)
    s = compute_stats(split)
    return page("Stats", "stats", render_stats(s), split=split)


@app.get("/trajectories", response_class=HTMLResponse)
async def list_trajectories(
    domain: str | None = None,
    q: str | None = None,
    source: str | None = None,
    page_num: int = Query(1, ge=1),
    split: str = DEFAULT_SPLIT,
):
    split = _valid_split(split)
    per = 50
    trajs = load_trajectories()

    # Filter
    filtered = trajs
    if source:
        filtered = [t for t in filtered if t.source == source]
    if domain:
        filtered = [t for t in filtered if (t.domain or "") == domain]
    if q:
        ql = q.lower()
        filtered = [
            t for t in filtered
            if ql in (t.instruction or "").lower() or ql in t.traj_id.lower()
        ]

    # Stats (always over the unfiltered set)
    n_steps = sum(t.length for t in trajs)
    domains = sorted({t.domain or "?" for t in trajs})
    sources = sorted({t.source for t in trajs})
    n_dom = len(domains)
    from collections import Counter
    src_counts = Counter(t.source for t in trajs)

    # Pagination
    total = len(filtered)
    start = (page_num - 1) * per
    page_items = filtered[start : start + per]

    # Build domain + source dropdowns
    dom_opts = ['<option value="">(all domains)</option>']
    for d in domains:
        sel = "selected" if d == domain else ""
        dom_opts.append(f'<option value="{html_escape(d)}" {sel}>{html_escape(d)}</option>')
    src_opts = ['<option value="">(all sources)</option>']
    for sn in sources:
        sel = "selected" if sn == source else ""
        src_opts.append(
            f'<option value="{html_escape(sn)}" {sel}>{html_escape(sn)} ({src_counts[sn]})</option>'
        )

    rows = []
    for t in page_items:
        ann_short = t.traj_id[:12]
        instr = (t.instruction or "")[:120]
        src_tag = (f'<span style="background:#1f3158;color:#7cc4ff;'
                   f'padding:1px 6px;border-radius:3px;font-size:10px;'
                   f'margin-left:6px">{html_escape(t.source)}</span>')
        rows.append(f"""<div class="row">
  <div class="id"><a href="/traj/{html_escape(t.traj_id)}{_split_qs(split)}">{html_escape(ann_short)}</a>{src_tag}</div>
  <div class="domain">{html_escape(t.domain or "?")}</div>
  <div class="meta">{t.length} steps</div>
  <div class="desc" title="{html_escape(t.instruction or "")}">{html_escape(instr)}</div>
</div>""")

    src_stat = "".join(
        f'<div class="stat"><div class="k">{html_escape(k)}</div><div class="v">{v}</div></div>'
        for k, v in src_counts.most_common()
    )
    body = f"""
<div class="stats">
  <div class="stat"><div class="k">Trajectories</div><div class="v">{len(trajs)}</div></div>
  {src_stat}
  <div class="stat"><div class="k">Steps</div><div class="v">{n_steps}</div></div>
  <div class="stat"><div class="k">Domains</div><div class="v">{n_dom}</div></div>
  <div class="stat"><div class="k">Filtered</div><div class="v">{total}</div></div>
</div>

<form class="filters" method="get">
  <input type="hidden" name="split" value="{html_escape(split)}">
  <input type="text" name="q" value="{html_escape(q or '')}" placeholder="search instruction / id">
  <select name="source">{"".join(src_opts)}</select>
  <select name="domain">{"".join(dom_opts)}</select>
  <button>filter</button>
  <a href="/trajectories{_split_qs(split)}" style="align-self:center;color:#8b94a3;font-size:13px">reset</a>
</form>

<div class="list">
  {"".join(rows) if rows else '<div class="empty">no trajectories match</div>'}
</div>

{pager_html(total, page_num,  per,
            f"/trajectories?split={quote(split)}&q={quote(q or '')}&domain={quote(domain or '')}&source={quote(source or '')}&")}
"""
    return page("Trajectories", "trajectories", body, split=split)


@app.get("/traj/{ann}", response_class=HTMLResponse)
async def show_trajectory(ann: str, split: str = DEFAULT_SPLIT):
    split = _valid_split(split)
    load_trajectories()
    t = _traj_by_ann.get(ann)
    if t is None:
        raise HTTPException(404, f"trajectory {ann} not found")

    # Build timeline: screen[i] → step[i] → screen[i+1] ...
    rows = []
    for i, step in enumerate(t.steps):
        screen = t.screens[i]
        val = (step.action_args or {}).get("value")
        val_html = (
            f'<span class="badge value">value: {html_escape(val)}</span>'
            if val else ""
        )
        rows.append(f"""<div class="tl-step">
  <img src="{img_url(screen)}" data-zoom>
  <div class="tl-info">
    <div>
      <span class="badge">step {i}</span>
      <span class="badge">{html_escape(step.action)}</span>
      {val_html}
      <span style="color:#8b94a3;font-size:12px;margin-left:8px">
        raw={html_escape(step.raw_action or "?")}
      </span>
    </div>
    <div class="desc"><b>screen_t:</b> {html_escape(Path(screen).name)}</div>
    <div class="desc"><b>screen_t+1:</b> {html_escape(Path(t.screens[i+1]).name)}</div>
  </div>
</div>""")
    # Final terminal screen
    if t.screens:
        last = t.screens[-1]
        rows.append(f"""<div class="tl-step">
  <img src="{img_url(last)}" data-zoom>
  <div class="tl-info">
    <div><span class="badge" style="background:#3a3f4d;color:#cdd2dc">final screen</span></div>
    <div class="desc">{html_escape(Path(last).name)}</div>
  </div>
</div>""")

    body = f"""
<div class="card">
  <h3>Trajectory</h3>
  <div class="kv">
    <div class="k">id</div><div class="v">{html_escape(t.traj_id)}</div>
    <div class="k">source</div><div class="v">{html_escape(t.source)}</div>
    <div class="k">domain</div><div class="v">{html_escape(t.domain or "?")}</div>
    <div class="k">length</div><div class="v">{t.length} steps · {len(t.screens)} screens</div>
    <div class="k">goal</div><div class="v">{html_escape(t.instruction or "")}</div>
  </div>
</div>

<div class="timeline">{"".join(rows)}</div>

<p style="margin-top:18px"><a href="/trajectories{_split_qs(split)}">‹ back to list</a></p>
"""
    return page(f"Traj {ann[:8]}", "trajectories", body, split=split)


@app.get("/tasks/{task}", response_class=HTMLResponse)
async def list_task(
    task: str,
    page_num: int = Query(1, ge=1),
    split: str = DEFAULT_SPLIT,
    source: str | None = None,
):
    if task not in TASK_DIRS:
        raise HTTPException(404)
    split = _valid_split(split)
    per = 50
    recs = load_task(task, split)
    # Optional filter by source (mind2web vs weblinx) — useful for spot-checks.
    if source:
        recs = [r for r in recs if r.get("source") == source]
    total = len(recs)
    start = (page_num - 1) * per
    rows = []
    for i, r in enumerate(recs[start : start + per], start=start):
        src = r.get("source") or "?"
        src_tag = (f'<span style="background:#1f3158;color:#7cc4ff;'
                   f'padding:1px 6px;border-radius:3px;font-size:10px;'
                   f'margin-left:6px">{html_escape(src)}</span>')
        if task == "ordering":
            line = f"k={r.get('k','?')} · src={r.get('source_traj','?')[:10]} · {html_escape((r.get('instruction') or '')[:80])}"
        elif task == "action_prediction":
            val = r.get("gold_value")
            extra = f" → {html_escape(str(val))}" if val else ""
            line = (
                f"<b>{html_escape(r.get('gold_action','?'))}</b>{extra} "
                f"· src={r.get('source_traj','?')[:10]} "
                f"· {html_escape((r.get('instruction') or '')[:60])}"
            )
        elif task == "transition":
            line = (
                f"variant={r.get('variant')} · neg={html_escape(r.get('neg_kind') or '?')} · "
                f"src={r.get('source_traj','?')[:10]} · "
                f"{html_escape((r.get('instruction') or '')[:60])}"
            )
        else:
            line = ""
        rows.append(f"""<div class="row" style="grid-template-columns:80px 1fr">
  <div class="id"><a href="/tasks/{task}/{i}{_split_qs(split)}">#{i}</a>{src_tag}</div>
  <div class="desc">{line}</div>
</div>""")

    # Source dropdown so users can isolate mind2web / weblinx instances.
    all_recs_full = load_task(task, split)
    from collections import Counter
    src_counts = Counter(r.get("source") or "?" for r in all_recs_full)
    src_opts = ['<option value="">(all sources)</option>']
    for sn, cnt in src_counts.most_common():
        sel = "selected" if sn == source else ""
        src_opts.append(
            f'<option value="{html_escape(sn)}" {sel}>{html_escape(sn)} ({cnt})</option>'
        )
    src_stat = "".join(
        f'<div class="stat"><div class="k">{html_escape(k)}</div><div class="v">{v}</div></div>'
        for k, v in src_counts.most_common()
    )

    body = f"""
<div class="stats">
  <div class="stat"><div class="k">Task</div><div class="v">{html_escape(task)}</div></div>
  <div class="stat"><div class="k">Split</div><div class="v">{html_escape(split)}</div></div>
  <div class="stat"><div class="k">Instances</div><div class="v">{total}</div></div>
  {src_stat}
</div>
<form class="filters" method="get">
  <input type="hidden" name="split" value="{html_escape(split)}">
  <select name="source">{"".join(src_opts)}</select>
  <button>filter</button>
  <a href="/tasks/{task}{_split_qs(split)}" style="align-self:center;color:#8b94a3;font-size:13px">reset</a>
</form>
<div class="list">{"".join(rows) if rows else '<div class="empty">no instances built yet — run scripts/build_evogui_bench.py</div>'}</div>
{pager_html(total, page_num, per, f"/tasks/{task}?split={quote(split)}&source={quote(source or '')}&")}
"""
    return page(f"{task}", task, body, split=split)


@app.get("/tasks/{task}/{idx}", response_class=HTMLResponse)
async def show_task(task: str, idx: int, split: str = DEFAULT_SPLIT):
    if task not in TASK_DIRS:
        raise HTTPException(404)
    split = _valid_split(split)
    recs = load_task(task, split)
    if idx < 0 or idx >= len(recs):
        raise HTTPException(404)
    r = recs[idx]

    src_traj = r.get("source_traj", "")
    src_tag = (f'<span style="background:#1f3158;color:#7cc4ff;'
               f'padding:2px 8px;border-radius:3px;font-size:11px;'
               f'margin-left:6px">{html_escape(r.get("source") or "?")}</span>')
    meta_card = f"""<div class="card">
  <h3>Instance #{idx} ({html_escape(task)}) {src_tag}</h3>
  <div class="kv">
    <div class="k">task_id</div><div class="v">{html_escape(r.get('task_id'))}</div>
    <div class="k">source traj</div>
    <div class="v"><a href="/traj/{html_escape(src_traj)}{_split_qs(split)}">{html_escape(src_traj)}</a></div>
    <div class="k">domain</div><div class="v">{html_escape(r.get('domain') or '?')}</div>
    <div class="k">goal</div><div class="v">{html_escape(r.get('instruction') or '')}</div>
  </div>
</div>"""

    body_parts = [meta_card]

    if task == "ordering":
        true_order = r.get("true_order") or []
        screens = r.get("screen_paths_shuffled") or []
        body_parts.append(f"""<div class="card">
  <h3>Shuffled screens (k={r.get('k','?')})</h3>
  <div class="kv">
    <div class="k">true order</div>
    <div class="v">{html_escape(true_order)} (positions in this list, 0-indexed)</div>
  </div>
</div>""")
        cands = []
        # Build a "rank in true order" lookup: which shuffled-position does
        # each chronological slot map to?  true_order is exactly that.
        rank_of = {pos: rank for rank, pos in enumerate(true_order)}
        for i, s in enumerate(screens):
            chron_idx = rank_of.get(i)
            badge = (f'<div class="kind">→ chrono #{chron_idx}</div>'
                     if chron_idx is not None else "")
            cands.append(f"""<div class="cand">
  <div class="label">shuffled #{i}</div>{badge}
  <img src="{img_url(s)}" data-zoom>
</div>""")
        body_parts.append(f'<div class="cands">{"".join(cands)}</div>')

    elif task == "action_prediction":
        s_t = r.get("screen_t")
        s_tp1 = r.get("screen_tp1")
        body_parts.append(f"""<div class="card">
  <h3>Gold</h3>
  <div class="kv">
    <div class="k">action</div><div class="v"><b>{html_escape(r.get('gold_action'))}</b></div>
    <div class="k">value</div><div class="v">{html_escape(r.get('gold_value') or '<none>')}</div>
    <div class="k">value required</div><div class="v">{r.get('value_required')}</div>
    <div class="k">options shown</div><div class="v">{html_escape(r.get('options'))}</div>
  </div>
</div>
<div class="cands">
  <div class="cand"><div class="label">screen_t</div><img src="{img_url(s_t)}" data-zoom></div>
  <div class="cand"><div class="label">screen_t+1</div><img src="{img_url(s_tp1)}" data-zoom></div>
</div>""")

    elif task == "transition":
        s_t = r.get("screen_t")
        cands = r.get("candidates") or []
        kinds = r.get("candidate_kinds") or []
        label = r.get("label")
        body_parts.append(f"""<div class="card">
  <h3>Forward question</h3>
  <div class="kv">
    <div class="k">variant</div><div class="v">{html_escape(r.get('variant'))}</div>
    <div class="k">label (positive idx)</div><div class="v"><b>#{label}</b></div>
    <div class="k">primary neg</div><div class="v">{html_escape(r.get('neg_kind') or '?')}</div>
  </div>
</div>
<div class="card">
  <h3>screen_t (start)</h3>
  <img src="{img_url(s_t)}" data-zoom class="hero-image">
</div>""")
        cand_html = []
        for i, (c, k) in enumerate(zip(cands, kinds)):
            cls = "pos" if i == label else "neg"
            cand_html.append(f"""<div class="cand {cls}">
  <div class="label">candidate {chr(ord('A')+i)}</div>
  <div class="kind">{html_escape(k)}</div>
  <img src="{img_url(c)}" data-zoom>
</div>""")
        body_parts.append(f'<div class="cands">{"".join(cand_html)}</div>')

    body_parts.append(f'<p style="margin-top:18px">'
                      f'<a href="/tasks/{task}{_split_qs(split)}">‹ back to list</a></p>')
    return page(f"{task} #{idx}", task, "".join(body_parts), split=split)


@app.get("/image")
async def serve_image(p: str):
    """Serve a screenshot file. Path-validated against SAFE_IMAGE_ROOTS."""
    try:
        path = Path(p).resolve()
    except Exception:
        raise HTTPException(400)
    if not path.exists() or not path.is_file():
        raise HTTPException(404)
    safe = any(str(path).startswith(str(root)) for root in SAFE_IMAGE_ROOTS)
    if not safe:
        raise HTTPException(403, "path not under SAFE_IMAGE_ROOTS")
    return FileResponse(path)


# ─────────────────────────── Main ───────────────────────────

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    print(f"EvoGUI Dataview starting on http://{host}:{port}")
    print(f"  workspace   = {HOME_WS}")
    print(f"  mind2web    = {RAW_DIR}")
    print(f"  weblinx     = {WEBLINX_RAW_DIR} (exists={WEBLINX_RAW_DIR.exists()})")
    print(f"  shots       = {SHOT_DIR}")
    print(f"  splits      = {SPLITS}")
    print(f"  default     = {DEFAULT_SPLIT}")
    print(f"ssh tunnel: ssh -L {port}:localhost:{port} <this-host>")
    uvicorn.run(app, host=host, port=port, log_level="info")
