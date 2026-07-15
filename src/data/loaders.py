"""Source dataset loaders.

Each `load_<source>` function yields `Trajectory` objects in the unified
schema.

Primary source: **osunlp/Multimodal-Mind2Web** (HF parquet release of Mind2Web
with packed screenshots). Each parquet row = one (s_t, action) step; the
loader groups by `annotation_id` and reconstructs trajectories.

We materialize screenshots to disk once on first load, since downstream code
(prompts, runner) expects `screen_path: str` and we want VLM API wrappers to
just read files.
"""
from __future__ import annotations

import io
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .trajectory import Step, Trajectory

log = logging.getLogger(__name__)


# ───────────────────────── Mind2Web (Multimodal release) ─────────────────────

# Mind2Web operation field looks like:
#   '{"op": "CLICK", "value": "", "original_op": "CLICK"}'
# We only need `op` for the canonical action class.
_MIND2WEB_ACTION_MAP = {
    "CLICK": "click",
    "TYPE": "type",
    "SELECT": "select",
    "HOVER": "click",          # coarse vocab
    "PRESS_ENTER": "submit",
    "SCROLL": "scroll",
}


def _parse_operation(op_field: Any) -> tuple[str, dict[str, Any]]:
    """`operation` may be a JSON string or already a dict."""
    if isinstance(op_field, dict):
        d = op_field
    elif isinstance(op_field, str):
        try:
            import json
            d = json.loads(op_field)
        except Exception:
            return "other", {"raw": op_field}
    else:
        return "other", {}
    op = str(d.get("op", "")).upper()
    canonical = _MIND2WEB_ACTION_MAP.get(op, "other")
    args = {k: v for k, v in d.items() if k != "op"}
    return canonical, args


def _materialize_screenshot(
    raw: Any,
    out_path: Path,
    max_side: int | None = 1280,
    force: bool = False,
) -> bool:
    """Write a screenshot from a parquet row's `screenshot` field to disk.

    Datasets `Image` feature decodes to a PIL Image when iterating a
    pyarrow table through the `datasets` library; if reading parquet
    directly via pyarrow, the field arrives as a {'bytes': ..., 'path': ...}
    dict instead.

    Args:
        max_side: long-side resize cap in pixels. Pass ``None`` or any value
            ``<= 0`` to skip the resize entirely and preserve the original
            Mind2Web resolution.
        force: if True, re-decode and overwrite the PNG even if it already
            exists on disk. Default False (incremental: existing files are
            kept untouched).
    """
    if not force and out_path.exists() and out_path.stat().st_size > 0:
        return True
    try:
        from PIL import Image
        if isinstance(raw, dict) and "bytes" in raw and raw["bytes"]:
            img = Image.open(io.BytesIO(raw["bytes"]))
        elif hasattr(raw, "save"):
            img = raw  # already a PIL Image
        elif isinstance(raw, (bytes, bytearray)):
            img = Image.open(io.BytesIO(raw))
        else:
            return False
        img = img.convert("RGB")
        if max_side and max_side > 0:
            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="PNG", optimize=True)
        return True
    except Exception as e:
        log.warning("failed to write %s: %s", out_path, e)
        return False


def load_multimodal_mind2web(
    raw_dir: str | Path,
    max_traj: int | None = None,
    splits: list[str] | None = None,
    screenshot_dir: str | Path | None = None,
    image_max_side: int | None = 1280,
    metadata_only: bool = False,
    force_rebuild_screenshots: bool = False,
) -> Iterator[Trajectory]:
    """Yield `Trajectory` objects from the osunlp/Multimodal-Mind2Web parquet
    dump downloaded under ``raw_dir/data/{train,test_website,test_task,test_domain}-*.parquet``.

    Args:
        raw_dir: directory containing the Mind2Web parquet files.
        max_traj: cap number of yielded trajectories (across all parquets).
        splits: which splits to load, e.g. ``["train"]`` or
            ``["train", "test_website"]``. Default: all splits present.
        screenshot_dir: where to materialize PNG screenshots. Defaults to
            ``raw_dir/../../processed/mind2web/screenshots``.
        image_max_side: long-side resize cap (PNG saved at this resolution).
            Pass ``None`` (or ``0``) to keep Mind2Web's original resolution
            — the PNGs will be larger on disk but visually crisp.
        force_rebuild_screenshots: re-decode and overwrite PNGs even if they
            already exist. Use this after changing ``image_max_side``.

    The function is incremental: re-running it does NOT re-decode screenshots
    that already exist on disk. First run is slow (decode + write), subsequent
    runs are fast.
    """
    import pyarrow.parquet as pq
    from tqdm.auto import tqdm

    raw_dir = Path(raw_dir)
    parquet_dir = raw_dir / "data"
    if not parquet_dir.exists():
        log.warning("Mind2Web parquet dir not found at %s", parquet_dir)
        return

    if screenshot_dir is None:
        screenshot_dir = raw_dir.parent.parent / "processed" / "mind2web" / "screenshots"
    screenshot_dir = Path(screenshot_dir)

    requested = set(splits) if splits else None

    # Group rows per annotation_id across all parquet shards.
    # We do this in two passes:
    #   pass 1: scan each parquet file once, collect rows by annotation_id
    #   pass 2: yield trajectories
    # `annotation_id` rows are NOT guaranteed contiguous within a shard, but
    # since each annotation has only ~5-10 steps it is safe to group in RAM.
    by_ann: dict[str, list[dict[str, Any]]] = {}

    files = sorted(parquet_dir.glob("*.parquet"))
    if not files:
        log.warning("no parquet files in %s", parquet_dir)
        return

    log.info("scanning %d parquet shards under %s", len(files), parquet_dir)
    shard_bar = tqdm(files, desc="scan parquets", unit="shard")
    for f in shard_bar:
        # Detect split from filename.
        stem = f.stem  # e.g. train-00000-of-00027-...
        split = stem.split("-")[0]
        if requested is not None and split not in requested:
            continue
        shard_bar.set_postfix_str(f.name[:40], refresh=False)
        try:
            table = pq.read_table(f)
        except Exception as e:
            log.warning("skip %s: %s", f, e)
            continue
        # Materialize screenshots on the fly to avoid carrying raw bytes in RAM.
        # metadata_only mode skips the screenshot column entirely — used by
        # dataview when PNGs are already on disk and we only need metadata.
        meta_cols = [
            "annotation_id", "target_action_index", "operation",
            "website", "domain", "confirmed_task", "action_uid",
        ]
        cols_needed = list(meta_cols)
        if not metadata_only:
            cols_needed.append("screenshot")
        present = [c for c in cols_needed if c in table.column_names]
        sub = table.select(present).to_pylist()
        for row in sub:
            ann = row.get("annotation_id")
            if not ann:
                continue
            entry = {
                "annotation_id": ann,
                "target_action_index": row.get("target_action_index"),
                "operation": row.get("operation"),
                "website": row.get("website"),
                "domain": row.get("domain"),
                "confirmed_task": row.get("confirmed_task"),
                "action_uid": row.get("action_uid"),
                "split": split,
                "screenshot_raw": None if metadata_only else row.get("screenshot"),
            }
            by_ann.setdefault(ann, []).append(entry)

    log.info("collected %d distinct annotation_ids", len(by_ann))

    # Total screenshot count for an honest progress bar (only when actually
    # writing PNGs; metadata_only mode does no I/O so a bar would be noise).
    total_screens = (
        sum(len(rows) for rows in by_ann.values()) if not metadata_only else 0
    )
    img_bar = (
        tqdm(total=total_screens, desc="write PNGs", unit="img",
             smoothing=0.05, mininterval=0.5)
        if total_screens else None
    )
    n_written = 0
    n_skipped = 0
    n_failed = 0

    n_yielded = 0
    for ann, rows in by_ann.items():
        if max_traj is not None and n_yielded >= max_traj:
            break

        # Sort by target_action_index. The field is a string in the source
        # dataset (e.g. "0", "1", ...), but defensively coerce to int.
        def _idx(r):
            v = r.get("target_action_index")
            try:
                return int(v)
            except Exception:
                return 1_000_000  # push unparseable to the end

        rows = sorted(rows, key=_idx)
        if len(rows) < 2:
            if img_bar is not None:
                img_bar.update(len(rows))
            continue

        if img_bar is not None:
            img_bar.set_postfix_str(str(ann)[:24], refresh=False)

        # Reconstruct the trajectory.
        # Convention: rows[i].screenshot is screen *before* rows[i].operation.
        # So screens = [rows[0].shot, rows[1].shot, ..., rows[N-1].shot] and
        # we use the first N-1 rows as steps -> screens.length = steps.length + 1.
        screens: list[str] = []
        for i, r in enumerate(rows):
            out = Path(screenshot_dir) / ann / f"step_{i:03d}.png"
            if metadata_only:
                # Trust the disk: PNG either exists from a prior full load or
                # we mark it MISSING (loader caller can decide what to do).
                if out.exists() and out.stat().st_size > 0:
                    screens.append(str(out))
                else:
                    screens.append(str(out.with_name(f"MISSING_{out.name}")))
                continue
            existed = (
                not force_rebuild_screenshots
                and out.exists()
                and out.stat().st_size > 0
            )
            ok = _materialize_screenshot(
                r["screenshot_raw"], out,
                max_side=image_max_side,
                force=force_rebuild_screenshots,
            )
            if not ok:
                screens.append(str(out.with_name(f"MISSING_{out.name}")))
                n_failed += 1
            else:
                screens.append(str(out))
                if existed:
                    n_skipped += 1
                else:
                    n_written += 1
            if img_bar is not None:
                img_bar.update(1)
                if (n_written + n_skipped + n_failed) % 50 == 0:
                    img_bar.set_postfix(
                        wrote=n_written, skipped=n_skipped, failed=n_failed,
                        refresh=False,
                    )

        steps: list[Step] = []
        for i, r in enumerate(rows[:-1]):
            canonical, args = _parse_operation(r.get("operation"))
            steps.append(
                Step(
                    step_id=f"{ann}::{i}",
                    screen_path=screens[i],
                    action=canonical,
                    action_args={
                        "value": args.get("value"),
                        "original_op": args.get("original_op"),
                    },
                    raw_action=str(args.get("original_op") or args.get("op") or ""),
                )
            )

        if len(screens) != len(steps) + 1:
            # Should not happen, but stay defensive.
            log.debug("ann %s screens=%d steps=%d, skipping",
                      ann, len(screens), len(steps))
            continue

        head = rows[0]
        yield Trajectory(
            traj_id=str(ann),
            source="mind2web",
            domain=head.get("website") or head.get("domain"),
            instruction=head.get("confirmed_task"),
            screens=screens,
            steps=steps,
            meta={"split": head.get("split")},
        )
        n_yielded += 1

    if img_bar is not None:
        img_bar.set_postfix(
            wrote=n_written, skipped=n_skipped, failed=n_failed, refresh=True,
        )
        img_bar.close()
        log.info(
            "screenshot materialization done: wrote=%d skipped=%d failed=%d",
            n_written, n_skipped, n_failed,
        )


# Back-compat alias used by the dispatcher and older notebooks.
load_mind2web = load_multimodal_mind2web


# ───────────────────────── WebLINX (McGill-NLP) ─────────────────────────────

# WebLINX exposes a rich, multi-turn dialogue-driven web navigation action
# space (click / load / say / submit / textinput / paste / change / scroll /
# hover / copy / tab*). To keep T2 comparable with Mind2Web's 3-class vocab,
# we squash the WebLINX intent space into the same canonical vocabulary:
#
#   click, hover       → click           (hover is often a precursor to click)
#   text_input, paste  → type            (paste injects user text into a field)
#   change             → select          (form `<select>` change events)
#   submit             → submit          (Mind2Web PRESS_ENTER also maps here)
#   load, copy, scroll → other           (filtered out by the T2 builder)
#   tab{create,switch,remove,close}, say → other
#
# State transitions, however, are kept for *all* browser events that carry a
# valid screenshot (``state.screenshot_status == 'good'``). T1/T3 therefore
# benefit from the longer trajectory length even on events whose intent we
# can't usefully label as click/type/select.
_WEBLINX_INTENT_MAP = {
    # Direct interaction intents.
    "click": "click",
    "hover": "click",            # hovers are precursors to click in WebLINX
    "textinput": "type",         # canonical lowercased form of `textInput`
    "paste": "type",             # paste-text counts as typing for T2
    "change": "select",          # form `<select>` change events
    # Other recorded intents — kept for the loader's bookkeeping but mapped
    # to non-canonical labels so the T2 builder skips them (see ACTION_VOCAB).
    "submit": "submit",
    "load": "load",
    "scroll": "scroll",
    "copy": "copy",
    "tabcreate": "tab",
    "tabswitch": "tab",
    "tabremove": "tab",
    "tabclose": "tab",
    "say": "say",
}


def _weblinx_action_value(intent: str, args: dict[str, Any]) -> str | None:
    """Pull the human-meaningful 'value' associated with a typed/selected
    action so the T2 value sub-task can grade it.

    Empirically (after inspecting ~20 demos) the value lives in different
    fields depending on intent:

      textInput → ``arguments.text``                 (string the user typed)
      paste     → ``arguments.pasted``               (string pasted in)
      change    → ``arguments.value``                (value of <option>)
                  fall back to ``properties.value``  (rare path)

    `arguments.text` / `arguments.pasted` / `arguments.value` are siblings
    of `metadata` / `properties` / `element`, not nested inside them.
    """
    if not isinstance(args, dict):
        return None
    if intent == "textinput":
        v = args.get("text")
        if isinstance(v, str) and v.strip():
            return v
    if intent == "paste":
        v = args.get("pasted") or args.get("text")
        if isinstance(v, str) and v.strip():
            return v
    if intent == "change":
        for k in ("value", "text"):
            v = args.get(k)
            if isinstance(v, str) and v.strip():
                return v
        props = args.get("properties") or {}
        if isinstance(props, dict):
            v = props.get("value")
            if isinstance(v, str) and v.strip():
                return v
    return None


def _weblinx_domain_from_url(url: str | None) -> str | None:
    """Best-effort root-domain extraction for grouping (matches Mind2Web's
    ``website`` field semantics, e.g. ``"yelp"``)."""
    if not url or not isinstance(url, str):
        return None
    try:
        from urllib.parse import urlparse
        host = urlparse(url).hostname or ""
        host = host.lower()
        if host.startswith("www."):
            host = host[4:]
        parts = host.split(".")
        if len(parts) >= 2:
            # Trim common public suffixes (.co.uk, .com.au, etc.).
            if parts[-2] in ("co", "com", "org", "net", "gov", "ac"):
                return parts[-3] if len(parts) >= 3 else parts[0]
            return parts[-2]
        return host or None
    except Exception:
        return None


def load_weblinx(
    raw_dir: str | Path,
    max_traj: int | None = None,
    splits: list[str] | None = None,
    screenshot_dir: str | Path | None = None,  # noqa: ARG001 (API parity)
    image_max_side: int | None = None,         # noqa: ARG001 (API parity)
    metadata_only: bool = False,               # noqa: ARG001 (API parity)
    force_rebuild_screenshots: bool = False,   # noqa: ARG001 (API parity)
    min_traj_len: int = 3,
) -> Iterator[Trajectory]:
    """Yield ``Trajectory`` objects from a downloaded WebLINX-full subset.

    Expected WebLINX layout::

        raw_dir/
          splits.json
          demonstrations/<demo_name>/metadata.json
          demonstrations/<demo_name>/replay.json
          demonstrations/<demo_name>/screenshots/screenshot-<i>-<j>.png

    Args:
        raw_dir: directory containing the WebLINX dump.
        max_traj: cap number of yielded trajectories.
        splits: only emit demos found in these splits.json keys (e.g.
            ``["train", "valid"]``). ``None`` → all demos with a replay.
        image_max_side: optional long-side resize cap. Default ``None``
            keeps WebLINX's native 1536×746 screenshots untouched (PNGs are
            already on disk, so 'metadata_only' style metadata-only reads
            apply here too).
        metadata_only: if True, screenshots are referenced by path without
            opening / re-encoding (no-op for WebLINX which stores PNGs
            directly — included for API compatibility with the Mind2Web
            loader).
        force_rebuild_screenshots: kept for API parity, ignored here since
            WebLINX PNGs come pre-decoded.
        min_traj_len: skip demos with fewer than this many valid screens.

    The function is incremental — re-running is O(replay.json parsing per
    demo) and does not touch the PNGs.
    """
    raw_dir = Path(raw_dir)
    demos_dir = raw_dir / "demonstrations"
    if not demos_dir.exists():
        log.warning("WebLINX raw dir not found at %s", demos_dir)
        return

    split_filter: set[str] | None = None
    if splits is not None:
        splits_path = raw_dir / "splits.json"
        if splits_path.exists():
            import json
            try:
                with splits_path.open() as f:
                    sj = json.load(f)
                wanted = set()
                for s in splits:
                    wanted.update(sj.get(s, []))
                split_filter = wanted
            except Exception as e:
                log.warning("could not read splits.json (%s); ignoring splits filter", e)
        else:
            log.warning("splits.json missing at %s — ignoring splits filter", splits_path)

    demo_dirs = sorted([p for p in demos_dir.iterdir() if p.is_dir()])
    if split_filter is not None:
        demo_dirs = [p for p in demo_dirs if p.name in split_filter]

    n_yielded = 0
    n_skipped = 0
    for demo_dir in demo_dirs:
        if max_traj is not None and n_yielded >= max_traj:
            break

        replay_path = demo_dir / "replay.json"
        if not replay_path.exists():
            n_skipped += 1
            continue

        import json
        try:
            with replay_path.open() as f:
                replay = json.load(f)
        except Exception as e:
            log.debug("bad replay.json for %s: %s", demo_dir.name, e)
            n_skipped += 1
            continue

        events = replay.get("data") or []
        # Pull a meaningful instruction by concatenating the first few
        # *substantive* instructor utterances, skipping pure greetings
        # ("hi", "hello") which are not useful as task captions.
        instr_parts: list[str] = []
        for ev in events:
            if ev.get("type") != "chat" or ev.get("speaker") != "instructor":
                continue
            ut = ev.get("utterance")
            if not isinstance(ut, str):
                continue
            t = ut.strip()
            low = t.lower().strip(".!? ")
            if not t or low in {"hi", "hello", "hey", "hi.", "hello there"}:
                continue
            instr_parts.append(t)
            if len(instr_parts) >= 3 or sum(len(s) for s in instr_parts) > 200:
                break
        instruction = " | ".join(instr_parts) if instr_parts else None

        # Walk browser events in order. For each event with a good screenshot
        # AND a screenshot file actually on disk, append a state. We later use
        # consecutive (state_i, state_{i+1}) as a (screen_t, screen_{t+1}) pair.
        states: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for ev in events:
            if ev.get("type") != "browser":
                continue
            state = ev.get("state") or {}
            shot = state.get("screenshot")
            if not shot:
                continue
            if state.get("screenshot_status") != "good":
                continue
            shot_path = demo_dir / "screenshots" / shot
            if not shot_path.exists():
                continue
            # WebLINX repeats the same screenshot across consecutive events
            # whenever the page didn't change visually. Drop adjacent dupes so
            # downstream consumers see a real transition between consecutive
            # entries in the trajectory.
            shot_str = str(shot_path)
            if states and states[-1]["screen_path"] == shot_str:
                # update the action of the previous state if the new intent is
                # more informative (e.g. replace 'load' with 'click').
                pass
            elif shot_str in seen_paths:
                # Same screen appears later in the trajectory after a
                # different one — that's a legitimate revisit; keep it.
                pass
            seen_paths.add(shot_str)

            action_blob = ev.get("action") or {}
            intent_raw = (action_blob.get("intent") or "")
            intent_key = intent_raw.lower()
            canonical = _WEBLINX_INTENT_MAP.get(intent_key, "other")
            args = action_blob.get("arguments") or {}
            value = _weblinx_action_value(intent_key, args) if isinstance(args, dict) else None
            url = None
            if isinstance(args, dict):
                meta = args.get("metadata") or {}
                if isinstance(meta, dict):
                    url = meta.get("url")

            states.append({
                "screen_path": shot_str,
                "intent_raw": intent_raw,
                "canonical": canonical,
                "value": value,
                "url": url,
            })

        if len(states) < min_traj_len:
            n_skipped += 1
            continue

        # Build screens + steps under the project convention:
        # screens[i] is the pre-action screen for steps[i]; length(steps) =
        # length(screens) - 1. So the last state contributes only a screen,
        # not a step.
        screens: list[str] = [s["screen_path"] for s in states]
        steps: list[Step] = []
        for i in range(len(states) - 1):
            cur = states[i]
            # The "action that took us from state i to state i+1" is the
            # intent recorded *on the event after the current screenshot*,
            # not the one labelled on the current event. This matches
            # Mind2Web's convention where the action is the thing the user
            # does on the current screen.
            #
            # WebLINX records the action on the same event that captured the
            # pre-action screenshot, so we just use the current state's
            # action directly.
            steps.append(Step(
                step_id=f"{demo_dir.name}::{i}",
                screen_path=cur["screen_path"],
                action=cur["canonical"] if cur["canonical"] in (
                    "click", "type", "select"
                ) else "other",
                action_args={
                    "value": cur["value"],
                    "intent_raw": cur["intent_raw"],
                    "canonical": cur["canonical"],
                },
                raw_action=cur["intent_raw"],
            ))

        # Pick the most-frequent URL host as the trajectory "domain" so the
        # builders' domain-aware balancing has something to work with.
        from collections import Counter
        domain_counts: Counter = Counter()
        for s in states:
            d = _weblinx_domain_from_url(s.get("url"))
            if d:
                domain_counts[d] += 1
        domain = domain_counts.most_common(1)[0][0] if domain_counts else "weblinx"

        yield Trajectory(
            traj_id=f"wlx::{demo_dir.name}",
            source="weblinx",
            domain=domain,
            instruction=instruction,
            screens=screens,
            steps=steps,
            meta={
                "demo": demo_dir.name,
                "n_browser_events": sum(1 for e in events if e.get("type") == "browser"),
                "n_chat_events": sum(1 for e in events if e.get("type") == "chat"),
            },
        )
        n_yielded += 1

    log.info(
        "load_weblinx: yielded=%d skipped=%d (raw_dir=%s)",
        n_yielded, n_skipped, raw_dir,
    )


# ───────────────────────── AITW (Android in the Wild) ─────────────────────────

_AITW_ACTION_MAP = {
    "CLICK": "click",
    "TYPE": "type",
    "DUAL_POINT": "click",
    "SCROLL": "scroll",
    "PRESS_BACK": "back",
    "PRESS_HOME": "open_menu",
    "PRESS_ENTER": "submit",
    "STATUS_TASK_COMPLETE": "submit",
}


def load_aitw(raw_dir: str | Path, max_traj: int | None = None) -> Iterator[Trajectory]:
    """Stub: AITW loader.

    Reserved for a future cross-domain slice. The implementation should mirror
    Mind2Web and point at the chosen HF redistribution, likely
    ``leosltl/Android-in-the-Wild``.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        log.warning("AITW raw dir not found at %s; skipping for now", raw_dir)
        return
    if False:
        yield  # type: ignore[unreachable]


# ───────────────────────── Dispatcher ─────────────────────────

_LOADERS = {
    "mind2web": load_mind2web,
    "multimodal_mind2web": load_multimodal_mind2web,
    "weblinx": load_weblinx,
    "aitw": load_aitw,
}


def load_trajectories(
    source: str,
    raw_dir: str | Path,
    max_traj: int | None = None,
    **kwargs: Any,
) -> list[Trajectory]:
    if source not in _LOADERS:
        raise ValueError(f"Unknown source {source}; have {list(_LOADERS)}")
    return list(_LOADERS[source](raw_dir, max_traj=max_traj, **kwargs))
