"""Build a failure-analysis folder with copied screenshots and summaries."""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TASK_FILES = {
    "ordering": "tasks/ordering/{split}.jsonl",
    "action_prediction": "tasks/action_prediction/{split}.jsonl",
    "transition": "tasks/transition/{split}.pairwise.jsonl",
}
DEFAULT_DATA_ROOT = Path("data")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_")[:120] or "case"


def is_failure(rec: dict[str, Any]) -> bool:
    return rec.get("pred") is None or rec.get("pred") != rec.get("gold")


def task_paths(data_root: Path, split: str) -> dict[str, Path]:
    return {task: data_root / tmpl.format(split=split) for task, tmpl in TASK_FILES.items()}


def prediction_paths(run_dir: Path, model: str, split: str) -> dict[str, Path]:
    pred = run_dir / "predictions"
    return {
        "ordering": pred / f"{model}.ordering.{split}.img512.nocache.jsonl",
        "action_prediction": pred / f"{model}.action_prediction.{split}.img512.nocache.jsonl",
        "transition": pred / f"{model}.transition_pairwise.{split}.img512.nocache.jsonl",
    }


def screen_number(path: str) -> int | None:
    m = re.search(r"step_(\d+)\.png$", path)
    if m:
        return int(m.group(1))
    m = re.search(r"screenshot-(\d+)-\d+\.png$", path)
    if m:
        return int(m.group(1))
    return None


def classify_ordering(task: dict[str, Any]) -> str:
    idx = task.get("sample_indices") or []
    if len(idx) >= 2 and all((b - a) == 1 for a, b in zip(idx, idx[1:])):
        return "local_adjacent_window"
    # Without the original full trajectory length, this is best-effort.
    diffs = [b - a for a, b in zip(idx, idx[1:])]
    if diffs and len(set(diffs)) <= 2 and max(diffs) >= 3:
        return "long_range_even_or_regular"
    return "random_temporal_subset"


def copy_image(src: str, dest_dir: Path, prefix: str) -> str:
    src_path = Path(src)
    ext = src_path.suffix or ".png"
    dest_name = safe_name(f"{prefix}_{src_path.stem}") + ext
    dest = dest_dir / dest_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dest)
    return dest.name


def case_images(task: str, task_rec: dict[str, Any]) -> list[tuple[str, str]]:
    if task == "ordering":
        return [
            (f"shuffled_{i}", path)
            for i, path in enumerate(task_rec["screen_paths_shuffled"], start=1)
        ]
    if task == "action_prediction":
        return [("before", task_rec["screen_t"]), ("after", task_rec["screen_tp1"])]
    if task == "transition":
        out = [("screen_t", task_rec["screen_t"])]
        out.extend(
            (f"candidate_{chr(ord('A') + i)}", path)
            for i, path in enumerate(task_rec["candidates"])
        )
        return out
    return []


def failure_reason(task: str, pred: dict[str, Any], task_rec: dict[str, Any]) -> str:
    if pred.get("pred") is None:
        return pred.get("parse_reason") or pred.get("error") or "null_prediction"
    if task == "ordering":
        return classify_ordering(task_rec)
    if task == "action_prediction":
        gold_value = pred.get("gold_value")
        pred_value = pred.get("pred_value")
        if pred.get("pred") != pred.get("gold"):
            return f"action_confusion:{pred.get('gold')}->{pred.get('pred')}"
        if gold_value != pred_value:
            return "value_mismatch"
    if task == "transition":
        return f"neg_kind:{pred.get('neg_kind') or task_rec.get('neg_kind')}"
    return "incorrect"


def summarize(preds: dict[str, list[dict[str, Any]]], tasks: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"tasks": {}, "distributions": {}}
    for task, rows in preds.items():
        failures = [r for r in rows if is_failure(r)]
        summary["tasks"][task] = {
            "n": len(rows),
            "failures": len(failures),
            "accuracy": (len(rows) - len(failures)) / len(rows) if rows else 0.0,
            "null_predictions": sum(1 for r in rows if r.get("pred") is None),
        }
        if task == "ordering":
            by_k: dict[str, Counter] = defaultdict(Counter)
            by_kind: dict[str, Counter] = defaultdict(Counter)
            for r in rows:
                t = tasks[task][r["task_id"]]
                outcome = "fail" if is_failure(r) else "ok"
                by_k[str(t["k"])][outcome] += 1
                by_kind[classify_ordering(t)][outcome] += 1
            summary["distributions"]["ordering_by_k"] = {
                k: dict(v) for k, v in sorted(by_k.items())
            }
            summary["distributions"]["ordering_by_sample_type"] = {
                k: dict(v) for k, v in sorted(by_kind.items())
            }
        elif task == "action_prediction":
            confusion = Counter(
                f"{r.get('gold')} -> {r.get('pred')}"
                for r in rows
                if is_failure(r)
            )
            summary["distributions"]["action_confusion"] = dict(confusion.most_common())
        elif task == "transition":
            by_neg: dict[str, Counter] = defaultdict(Counter)
            for r in rows:
                t = tasks[task][r["task_id"]]
                outcome = "fail" if is_failure(r) else "ok"
                by_neg[str(r.get("neg_kind") or t.get("neg_kind"))][outcome] += 1
            summary["distributions"]["transition_by_neg_kind"] = {
                k: dict(v) for k, v in sorted(by_neg.items())
            }
    return summary


def select_cases(preds: dict[str, list[dict[str, Any]]], tasks: dict[str, dict[str, dict[str, Any]]], n_cases: int) -> list[dict[str, Any]]:
    targets = [("ordering", 2), ("action_prediction", 2), ("transition", 1)]
    selected: list[dict[str, Any]] = []
    seen_reasons: set[str] = set()
    for task, limit in targets:
        picked = 0
        for pred in preds[task]:
            if not is_failure(pred):
                continue
            task_rec = tasks[task][pred["task_id"]]
            reason = failure_reason(task, pred, task_rec)
            key = f"{task}:{reason}"
            if picked > 0 and key in seen_reasons:
                continue
            selected.append({
                "task": task,
                "reason": reason,
                "prediction": pred,
                "task_record": task_rec,
            })
            seen_reasons.add(key)
            picked += 1
            if picked >= limit or len(selected) >= n_cases:
                break
        if len(selected) >= n_cases:
            break
    return selected[:n_cases]


def write_case(case_dir: Path, idx: int, case: dict[str, Any]) -> dict[str, Any]:
    task = case["task"]
    pred = case["prediction"]
    task_rec = case["task_record"]
    case_id = f"case_{idx:02d}_{task}_{safe_name(pred['task_id'])}"
    dest = case_dir / case_id
    images_dir = dest / "images"
    copied = []
    for label, src in case_images(task, task_rec):
        copied_name = copy_image(src, images_dir, label)
        copied.append({"label": label, "source": src, "file": f"images/{copied_name}"})

    manifest = {
        "case_id": case_id,
        "task": task,
        "reason": case["reason"],
        "task_id": pred["task_id"],
        "source": task_rec.get("source"),
        "domain": task_rec.get("domain"),
        "instruction": task_rec.get("instruction"),
        "pred": pred.get("pred"),
        "gold": pred.get("gold"),
        "raw_text": pred.get("raw_text"),
        "extra": {
            "gold_value": pred.get("gold_value"),
            "pred_value": pred.get("pred_value"),
            "neg_kind": pred.get("neg_kind") or task_rec.get("neg_kind"),
            "k": task_rec.get("k"),
            "sample_indices": task_rec.get("sample_indices"),
        },
        "images": copied,
    }
    write_json(dest / "case.json", manifest)

    lines = [
        f"# {case_id}",
        "",
        f"- task: `{task}`",
        f"- reason: `{case['reason']}`",
        f"- task_id: `{pred['task_id']}`",
        f"- source/domain: `{task_rec.get('source')}` / `{task_rec.get('domain')}`",
        f"- instruction: {task_rec.get('instruction')}",
        f"- pred: `{pred.get('pred')}`",
        f"- gold: `{pred.get('gold')}`",
        f"- raw: `{pred.get('raw_text')}`",
        "",
        "## Images",
        "",
    ]
    for item in copied:
        lines.extend([f"### {item['label']}", f"![]({item['file']})", ""])
    (dest / "README.md").write_text("\n".join(lines) + "\n")
    return manifest


def _fmt_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _task_cn(task: str) -> str:
    return {
        "ordering": "Screenshot ordering",
        "action_prediction": "Action prediction",
        "transition": "State-transition detection",
    }.get(task, task)


def _reason_cn(case: dict[str, Any]) -> str:
    task = case.get("task")
    reason = str(case.get("reason", ""))
    pred = _fmt_value(case.get("pred"))
    gold = _fmt_value(case.get("gold"))
    extra = case.get("extra") or {}

    if reason in {"null_prediction", "no_json_object", "max_output_tokens_exhausted"}:
        return (
            "The model did not produce a parseable answer. This usually means "
            "the output did not follow the required JSON format, the answer was empty, "
            "or the output token budget was exhausted before a valid answer appeared."
        )
    if task == "ordering":
        k = extra.get("k")
        idx = extra.get("sample_indices")
        if reason == "random_temporal_subset":
            return (
                "This is a random temporal subset for the ordering task. Screenshots "
                "are not necessarily adjacent, so the model must infer chronology from "
                "GUI state details. "
                f"For this case, k={k} and sampled steps are {idx}. The predicted order "
                f"is {pred}, while the gold order is {gold}, indicating that the model "
                "misordered visually similar states."
            )
        if reason == "long_range_even_or_regular":
            return (
                "This is a long-range or regularly sampled ordering case. Screenshots "
                "may skip multiple real interaction steps. "
                f"For this case, k={k} and sampled steps are {idx}. The model must judge "
                f"page evolution over a longer horizon, but prediction {pred} does not "
                f"match the gold answer {gold}."
            )
        if reason == "local_adjacent_window":
            return (
                "This is a local adjacent-window ordering case. Screenshots are closer "
                "to consecutive interaction steps, but neighboring states can differ only subtly. "
                f"The model predicted {pred}; the correct order is {gold}. Such errors "
                "usually come from missing small UI changes."
            )
        return f"The ordering task requires a complete sequence; prediction {pred} does not match gold order {gold}."
    if task == "action_prediction":
        if reason.startswith("action_confusion:"):
            confusion = reason.removeprefix("action_confusion:")
            return (
                f"The model predicted the wrong next-action type: {confusion}. "
                "This suggests that the model sees the page but fails to identify whether "
                "the user should click, type, select, or take another GUI action."
            )
        if reason == "value_mismatch":
            return (
                "The action type is correct, but the action argument or input value is wrong. "
                f"The gold value is {extra.get('gold_value')}; the predicted value is {extra.get('pred_value')}."
            )
        return f"For action prediction, the model predicted {pred}, while the gold answer is {gold}."
    if task == "transition":
        neg_kind = extra.get("neg_kind")
        if str(neg_kind) == "semantic_tempting":
            return (
                "This is a semantic-tempting negative: the candidate screenshot appears "
                "semantically related to the user goal, but it is not the true next state. "
                "The model selected the wrong candidate, suggesting that it relied on "
                "semantic similarity without verifying whether the transition actually occurred."
            )
        if neg_kind:
            return (
                f"This is a {neg_kind} negative for state-transition detection. "
                f"The model predicted {pred}; the gold answer is {gold}. "
                "It did not accurately distinguish the true next state from a distractor."
            )
        return f"For state-transition detection, the model predicted {pred}, while the gold answer is {gold}."
    return f"The model predicted {pred}, while the gold answer is {gold}; the two do not match."


def _question_cn(case: dict[str, Any]) -> str:
    task = case.get("task")
    instruction = _fmt_value(case.get("instruction"))
    extra = case.get("extra") or {}

    if task == "ordering":
        k = extra.get("k")
        sample_indices = extra.get("sample_indices")
        return (
            f"The model receives {k or 'multiple'} shuffled GUI screenshots and must "
            "recover their true temporal order from page content and state changes. "
            f"The sampled steps are {sample_indices}. Original user goal: {instruction}"
        )
    if task == "action_prediction":
        return (
            "The model receives the current GUI and neighboring-state context, then "
            "predicts the user's next GUI action, such as click, type, or select. "
            "When an action requires an argument, it must also predict the corresponding "
            f"input value or target. Original user goal: {instruction}"
        )
    if task == "transition":
        neg_kind = extra.get("neg_kind")
        return (
            "The model receives the current GUI and a candidate successor GUI, then "
            "judges whether the candidate is the true state after the next action. "
            f"The distractor type is {neg_kind or 'unknown'}. Original user goal: {instruction}"
        )
    return f"The model must solve the corresponding GUI reasoning task from screenshots. Original user goal: {instruction}"


def _distribution_cards(summary: dict[str, Any]) -> str:
    cards = []
    for name, dist in summary.get("distributions", {}).items():
        rows = []
        for key, counts in list(dist.items())[:12]:
            if isinstance(counts, dict):
                ok = int(counts.get("ok", 0))
                fail = int(counts.get("fail", 0))
                total = ok + fail
                fail_rate = fail / total if total else 0.0
                rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(key))}</td>"
                    f"<td>{ok}</td>"
                    f"<td>{fail}</td>"
                    f"<td>{_pct(fail_rate)}</td>"
                    "</tr>"
                )
            else:
                rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(key))}</td>"
                    f"<td>-</td>"
                    f"<td>{int(counts)}</td>"
                    "<td>-</td>"
                    "</tr>"
                )
        cards.append(
            '<section class="dist-card">'
            f"<h3>{html.escape(name.replace('_', ' '))}</h3>"
            '<table class="mini-table">'
            "<thead><tr><th>Bucket</th><th>Ok</th><th>Fail</th><th>Fail rate</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody>"
            "</table>"
            "</section>"
        )
    return "".join(cards)


def _case_card(case: dict[str, Any]) -> str:
    case_id = case["case_id"]
    images = []
    for item in case.get("images", []):
        src = html.escape(f"cases/{case_id}/{item['file']}")
        label = html.escape(item["label"])
        source = html.escape(Path(item.get("source", "")).name)
        images.append(
            '<figure class="shot">'
            f'<a href="{src}" target="_blank" rel="noreferrer"><img src="{src}" loading="lazy"></a>'
            f"<figcaption><b>{label}</b><span>{source}</span></figcaption>"
            "</figure>"
        )

    gold_order = ""
    if case.get("task") == "ordering" and isinstance(case.get("gold"), list):
        ordered = []
        case_images = case.get("images", [])
        for rank, image_idx in enumerate(case["gold"], start=1):
            if not isinstance(image_idx, int) or image_idx < 0 or image_idx >= len(case_images):
                continue
            item = case_images[image_idx]
            src = html.escape(f"cases/{case_id}/{item['file']}")
            label = html.escape(item["label"])
            source = html.escape(Path(item.get("source", "")).name)
            ordered.append(
                '<figure class="shot gold-shot">'
                f'<a href="{src}" target="_blank" rel="noreferrer"><img src="{src}" loading="lazy"></a>'
                f"<figcaption><b>#{rank}: {label}</b><span>{source}</span></figcaption>"
                "</figure>"
            )
        if ordered:
            gold_order = (
                '<section class="gold-order">'
                "<h3>Correct Order</h3>"
                '<p class="hint">Images reordered according to the gold answer.</p>'
                f'<div class="image-strip gold-strip">{"".join(ordered)}</div>'
                "</section>"
            )

    raw_text = html.escape(_fmt_value(case.get("raw_text")))
    instruction = html.escape(_fmt_value(case.get("instruction")))
    pred = html.escape(_fmt_value(case.get("pred")))
    gold = html.escape(_fmt_value(case.get("gold")))
    task = html.escape(case["task"])
    task_cn = html.escape(_task_cn(case["task"]))
    reason = html.escape(case["reason"])
    reason_cn = html.escape(_reason_cn(case))
    question_cn = html.escape(_question_cn(case))
    domain = html.escape(_fmt_value(case.get("domain")))
    task_id = html.escape(case["task_id"])
    extra = html.escape(json.dumps(case.get("extra", {}), ensure_ascii=False, indent=2))

    return f"""
    <article class="case-card" id="{html.escape(case_id)}">
      <div class="case-head">
        <div>
          <div class="eyebrow">{task} / {domain}</div>
          <h2>{html.escape(case_id)}</h2>
        </div>
        <a class="open-json" href="cases/{html.escape(case_id)}/case.json" target="_blank" rel="noreferrer">case.json</a>
      </div>
      <div class="badges">
        <span class="badge danger">reason: {reason}</span>
        <span class="badge">task_id: {task_id}</span>
      </div>
      <section class="question-cn">
        <h3>Question Description</h3>
        <p><b>{task_cn}：</b>{question_cn}</p>
      </section>
      <section class="reason-cn">
        <h3>Failure Analysis</h3>
        <p><b>{task_cn}：</b>{reason_cn}</p>
      </section>
      <p class="instruction">{instruction}</p>
      <div class="compare">
        <div><span>Prediction</span><code>{pred}</code></div>
        <div><span>Gold</span><code>{gold}</code></div>
      </div>
      {gold_order}
      <h3 class="subhead">Input Screenshots</h3>
      <div class="image-strip">{''.join(images)}</div>
      <details>
        <summary>Raw model output and extra metadata</summary>
        <div class="details-grid">
          <pre>{raw_text}</pre>
          <pre>{extra}</pre>
        </div>
      </details>
    </article>
    """


def write_methodology_page(out_dir: Path) -> None:
    html_text = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>EvoGUI Task Methodology</title>
  <style>
    :root {
      --bg: #f6f7fb;
      --panel: #ffffff;
      --text: #121826;
      --muted: #65758b;
      --line: #d9e1ec;
      --accent: #315efb;
      --green: #047857;
      --orange: #c2410c;
      --shadow: 0 18px 48px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: radial-gradient(circle at top left, #e9efff 0, transparent 32rem), var(--bg);
      color: var(--text);
      font: 15px/1.7 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      padding: 42px 44px 24px;
      background: rgba(255, 255, 255, 0.8);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(12px);
    }
    main { max-width: 1120px; margin: 0 auto; padding: 28px 24px 56px; }
    h1 { margin: 0 0 10px; font-size: 34px; line-height: 1.12; letter-spacing: -0.03em; }
    h2 { margin: 0 0 12px; font-size: 24px; letter-spacing: -0.02em; }
    h3 { margin: 18px 0 8px; font-size: 16px; }
    p { margin-top: 0; }
    a { color: var(--accent); text-decoration: none; }
    .subtitle { color: var(--muted); max-width: 860px; margin-bottom: 0; }
    .back { display: inline-block; margin-bottom: 18px; font-weight: 650; }
    .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
    .card, .task-card, .note {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 20px;
      box-shadow: var(--shadow);
      padding: 20px;
    }
    .card strong { display: block; color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em; margin-bottom: 8px; }
    .card span { font-size: 22px; font-weight: 760; letter-spacing: -0.03em; }
    .task-card { margin-top: 18px; }
    .task-head { display: flex; justify-content: space-between; gap: 16px; align-items: start; margin-bottom: 8px; }
    .badge { display: inline-block; border-radius: 999px; padding: 4px 10px; border: 1px solid var(--line); color: var(--muted); background: #f9fafb; font-size: 13px; }
    .steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }
    .step { border: 1px solid var(--line); border-radius: 16px; padding: 14px; background: #fbfdff; }
    .step b { display: block; margin-bottom: 6px; }
    .metric { border-left: 4px solid var(--green); padding-left: 12px; background: #ecfdf5; border-radius: 12px; padding-top: 10px; padding-bottom: 10px; }
    .risk { border-left: 4px solid var(--orange); padding-left: 12px; background: #fff7ed; border-radius: 12px; padding-top: 10px; padding-bottom: 10px; }
    ul { padding-left: 20px; margin-bottom: 0; }
    li { margin: 6px 0; }
    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      background: #eef2ff;
      border: 1px solid #dbe3ff;
      padding: 1px 5px;
      border-radius: 6px;
    }
    @media (max-width: 900px) {
      header { padding: 30px 22px 20px; }
      .grid, .steps { grid-template-columns: 1fr; }
      main { padding: 22px 18px 44px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>EvoGUI Task Construction and Evaluation Methodology</h1>
    <p class="subtitle">This page explains the task definitions behind failure cases: where the data comes from, how questions are constructed, how models are tested, and how each metric should be interpreted.</p>
  </header>
  <main>
    <a class="back" href="index.html">Back to Failure Analysis</a>

    <section class="grid">
      <div class="card"><strong>Data Source</strong><span>Real GUI Trajectories</span><p>Webpage screenshots, user instructions, and consecutive interaction states are extracted from Mind2Web, WebLINX, and related trajectory sources.</p></div>
      <div class="card"><strong>Test Unit</strong><span>One JSONL Sample</span><p>Each line is one question containing screenshot paths, the original goal, gold labels, and task-specific candidates.</p></div>
      <div class="card"><strong>Evaluation Principle</strong><span>Strict Reproducibility</span><p>Task construction uses fixed seeds, stable sorting, and manifest verification so samples and file contents remain identical across runs.</p></div>
    </section>

    <section class="task-card">
      <div class="task-head">
        <div>
          <h2>1. Ordering: Screenshot Ordering</h2>
          <p>The goal is to recover the temporal order of shuffled screenshots from a real trajectory.</p>
        </div>
        <span class="badge">Multi-image Temporal Reasoning</span>
      </div>
      <div class="steps">
        <div class="step"><b>Construction</b>Sample k screenshots from a real GUI trajectory, record their original step indices, and shuffle the screenshots to create the input list.</div>
        <div class="step"><b>Evaluation</b>The model sees the shuffled screenshots and the user goal, then outputs a permutation from earliest to latest.</div>
        <div class="step"><b>Rationale</b>This tests whether a model understands how page states evolve through actions, not just single-image content.</div>
      </div>
      <h3>Sample Types</h3>
      <ul>
        <li><code>local_adjacent_window</code>: local consecutive windows, where screenshots are closer to single-step transitions but differences can be subtle.</li>
        <li><code>long_range_even_or_regular</code>: long-gap or regular samples that may skip multiple interaction steps.</li>
        <li><code>random_temporal_subset</code>: random temporal subsets, usually the hardest because the model must combine multiple state cues.</li>
      </ul>
      <p class="metric"><b>Metric:</b> The main metric is exact match over the full order. Any wrong position makes the whole sample incorrect, so the task is stricter than binary or action classification.</p>
      <p class="risk"><b>Common failures:</b> Very small page changes, subtle dialog/form states, non-adjacent candidate screenshots, or sorting mostly by visual similarity.</p>
    </section>

    <section class="task-card">
      <div class="task-head">
        <div>
          <h2>2. Action Prediction: Next-Action Recovery</h2>
          <p>The goal is to predict which GUI action the user will take next on the current page.</p>
        </div>
        <span class="badge">Action and Argument Reasoning</span>
      </div>
      <div class="steps">
        <div class="step"><b>Construction</b>Use the current screenshot, next-state screenshot, and true user action from a consecutive trajectory. Actions include click, type, select, and optional values or targets.</div>
        <div class="step"><b>Evaluation</b>The model predicts the next action type from the current GUI context and user goal. When required, it also predicts the action argument or input text.</div>
        <div class="step"><b>Rationale</b>This tests whether a model can map a natural-language goal onto a concrete GUI operation instead of merely describing the page.</div>
      </div>
      <p class="metric"><b>Metric:</b> <code>top1</code> measures whether the action type is correct; <code>joint</code> is stricter and requires both action type and argument/value to be correct.</p>
      <p class="risk"><b>Common failures:</b> Confusing type with click, confusing select with click, predicting the right action type but wrong input value, or targeting the wrong control.</p>
    </section>

    <section class="task-card">
      <div class="task-head">
        <div>
          <h2>3. Transition: Successor-State Detection</h2>
          <p>The goal is to decide whether a candidate GUI is the true successor state after the next action.</p>
        </div>
        <span class="badge">Candidate-State Discrimination</span>
      </div>
      <div class="steps">
        <div class="step"><b>Construction</b>Use the current screenshot and true next state as a positive example, then construct negative candidates such as semantic temptations, wrong temporal states, or screenshots from other positions.</div>
        <div class="step"><b>Evaluation</b>The model sees the current screenshot, user goal, and candidate successor screenshot, then decides whether the candidate is the true next state or selects the correct state among candidates.</div>
        <div class="step"><b>Rationale</b>This tests whether a model understands the causal relation that actions change states, not just whether two screenshots look similar.</div>
      </div>
      <p class="metric"><b>Metric:</b> In the pairwise setting, accuracy is computed as a binary decision over whether the candidate is the true successor state.</p>
      <p class="risk"><b>Common failures:</b> <code>semantic_tempting</code> negatives look related to the user goal but are not the real next state, which can lure models into relying on semantic similarity instead of trajectory causality.</p>
    </section>

    <section class="note">
      <h2>End-to-End Evaluation Flow</h2>
      <ul>
        <li>Build task JSONL files with fixed seeds and stable sorting so the task set is reproducible.</li>
        <li>The evaluation script reads JSONL records one by one, resizes screenshots to the specified <code>image_side</code>, and calls local Qwen or Ark/Doubao API models.</li>
        <li>Each prediction is flushed immediately to prediction JSONL so interrupted long runs do not lose completed samples.</li>
        <li>After evaluation, analysis scripts aggregate accuracy, failure distributions, and representative failure cases into this report.</li>
      </ul>
    </section>
  </main>
</body>
</html>
"""
    (out_dir / "methodology.html").write_text(html_text)


def write_index(out_dir: Path, cases: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    stats = summary["tasks"]
    total_n = sum(v["n"] for v in stats.values())
    total_failures = sum(v["failures"] for v in stats.values())
    overall_acc = (total_n - total_failures) / total_n if total_n else 0.0
    stat_cards = [
        f"""
        <section class="stat-card">
          <div class="stat-label">Overall</div>
          <div class="stat-value">{_pct(overall_acc)}</div>
          <div class="stat-sub">{total_failures} failures / {total_n} samples</div>
        </section>
        """
    ]
    for task, v in stats.items():
        stat_cards.append(
            f"""
            <section class="stat-card">
              <div class="stat-label">{html.escape(task)}</div>
              <div class="stat-value">{_pct(v['accuracy'])}</div>
              <div class="stat-sub">{v['failures']} failures / {v['n']} samples, null={v['null_predictions']}</div>
            </section>
            """
        )

    toc = "".join(
        f'<a href="#{html.escape(c["case_id"])}">{html.escape(c["task"])}: {html.escape(c["reason"])}</a>'
        for c in cases
    )
    case_cards = "".join(_case_card(c) for c in cases)
    dist_cards = _distribution_cards(summary)
    html_text = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Failure Analysis</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7fb;
      --panel: #ffffff;
      --panel-soft: #f9fafb;
      --text: #121826;
      --muted: #65758b;
      --line: #d9e1ec;
      --accent: #315efb;
      --danger: #c2410c;
      --danger-bg: #fff3ed;
      --shadow: 0 18px 48px rgba(15, 23, 42, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at top left, #e9efff 0, transparent 32rem), var(--bg);
      color: var(--text);
      font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    header {{
      padding: 36px 40px 22px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.76);
      backdrop-filter: blur(12px);
      position: sticky;
      top: 0;
      z-index: 10;
    }}
    h1, h2, h3, p {{ margin-top: 0; }}
    h1 {{ font-size: 32px; line-height: 1.1; margin-bottom: 8px; letter-spacing: -0.03em; }}
    .subtitle {{ color: var(--muted); max-width: 860px; margin-bottom: 18px; }}
    .layout {{ display: grid; grid-template-columns: 260px 1fr; gap: 24px; padding: 24px 40px 48px; }}
    nav {{
      position: sticky;
      top: 155px;
      align-self: start;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: var(--shadow);
      padding: 16px;
      max-height: calc(100vh - 180px);
      overflow: auto;
    }}
    nav h3 {{ font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; }}
    nav a {{
      display: block;
      color: var(--text);
      text-decoration: none;
      padding: 9px 10px;
      border-radius: 10px;
      border: 1px solid transparent;
    }}
    nav a:hover {{ border-color: var(--line); background: var(--panel-soft); color: var(--accent); }}
    .stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
    .stat-card, .dist-card, .case-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: var(--shadow);
    }}
    .stat-card {{ padding: 16px; }}
    .stat-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }}
    .stat-value {{ font-size: 30px; font-weight: 760; letter-spacing: -0.04em; margin: 5px 0; }}
    .stat-sub {{ color: var(--muted); font-size: 13px; }}
    main {{ min-width: 0; }}
    .section-title {{ margin: 28px 0 12px; font-size: 20px; }}
    .dist-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
    .dist-card {{ padding: 16px; overflow: hidden; }}
    .mini-table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    .mini-table th, .mini-table td {{ border-bottom: 1px solid var(--line); padding: 7px 4px; text-align: left; }}
    .mini-table th {{ color: var(--muted); font-weight: 650; }}
    .case-card {{ padding: 22px; margin-bottom: 20px; scroll-margin-top: 170px; }}
    .case-head {{ display: flex; justify-content: space-between; gap: 16px; align-items: start; }}
    .case-head h2 {{ font-size: 20px; line-height: 1.25; word-break: break-word; margin-bottom: 8px; }}
    .eyebrow {{ color: var(--muted); text-transform: uppercase; letter-spacing: .08em; font-size: 12px; font-weight: 700; }}
    .open-json {{ color: var(--accent); text-decoration: none; white-space: nowrap; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 12px; }}
    .badge {{ border: 1px solid var(--line); background: var(--panel-soft); border-radius: 999px; padding: 4px 9px; color: var(--muted); }}
    .badge.danger {{ color: var(--danger); background: var(--danger-bg); border-color: #fed7aa; }}
    .question-cn, .reason-cn {{
      border: 1px solid #fde68a;
      background: #fffbeb;
      border-radius: 16px;
      padding: 12px 14px;
      margin: 12px 0;
    }}
    .question-cn {{
      border-color: #bfdbfe;
      background: #eff6ff;
    }}
    .question-cn h3, .reason-cn h3 {{ margin: 0 0 6px; font-size: 15px; }}
    .question-cn p, .reason-cn p {{ margin-bottom: 0; }}
    .instruction {{ background: var(--panel-soft); border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; }}
    .compare {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 14px 0; }}
    .compare div {{ border: 1px solid var(--line); border-radius: 14px; padding: 12px; background: #fff; }}
    .compare span {{ display: block; color: var(--muted); font-size: 12px; margin-bottom: 6px; text-transform: uppercase; letter-spacing: .08em; }}
    code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    code {{ white-space: pre-wrap; word-break: break-word; }}
    .image-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      align-items: start;
      margin: 16px 0;
    }}
    .subhead, .gold-order h3 {{ margin: 18px 0 4px; font-size: 15px; }}
    .hint {{ color: var(--muted); margin-bottom: 10px; }}
    .gold-order {{
      border: 1px solid #bfdbfe;
      background: #eff6ff;
      border-radius: 16px;
      padding: 12px 12px 2px;
      margin: 14px 0;
    }}
    .gold-strip {{ grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); }}
    .gold-shot {{ border-color: #93c5fd; }}
    .shot {{ margin: 0; border: 1px solid var(--line); border-radius: 16px; overflow: hidden; background: #fff; }}
    .shot img {{ width: 100%; height: 260px; object-fit: contain; display: block; background: #eef2f7; }}
    .shot figcaption {{ display: flex; justify-content: space-between; gap: 8px; padding: 8px 10px; color: var(--muted); font-size: 12px; }}
    .shot figcaption span {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    details {{ border-top: 1px solid var(--line); padding-top: 12px; }}
    summary {{ cursor: pointer; color: var(--accent); font-weight: 650; }}
    .details-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 10px; }}
    pre {{ margin: 0; padding: 12px; background: #0f172a; color: #e2e8f0; border-radius: 14px; overflow: auto; max-height: 300px; }}
    @media (max-width: 980px) {{
      header {{ position: static; padding: 28px 20px 18px; }}
      .layout {{ display: block; padding: 18px 20px 36px; }}
      nav {{ position: static; margin-bottom: 18px; max-height: none; }}
      .stats, .compare, .details-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Failure Analysis</h1>
    <p class="subtitle">Selected representative failures with full screenshot context, prediction/gold comparison, and aggregate failure breakdowns.</p>
    <section class="stats">{''.join(stat_cards)}</section>
  </header>
  <div class="layout">
    <nav>
      <h3>Cases</h3>
      {toc}
      <h3 style="margin-top:18px;">Data</h3>
      <a href="methodology.html" target="_blank" rel="noreferrer">methodology.html</a>
      <a href="failure_distribution.json" target="_blank" rel="noreferrer">failure_distribution.json</a>
      <a href="cases.csv" target="_blank" rel="noreferrer">cases.csv</a>
      <a href="cases.json" target="_blank" rel="noreferrer">cases.json</a>
    </nav>
    <main>
      <h2 class="section-title">Failure Breakdown</h2>
      <div class="dist-grid">{dist_cards}</div>
      <h2 class="section-title">Selected Cases</h2>
      {case_cards}
    </main>
  </div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html_text)
    write_methodology_page(out_dir)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="evogui_bench")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-cases", type=int, default=5)
    args = parser.parse_args()

    out_dir = args.out_dir or Path("results/failure_analysis") / f"{args.run_dir.name}_{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)

    task_map_paths = task_paths(args.data_root, args.split)
    pred_paths = prediction_paths(args.run_dir, args.model, args.split)
    tasks = {
        task: {r["task_id"]: r for r in read_jsonl(path)}
        for task, path in task_map_paths.items()
    }
    preds = {task: read_jsonl(path) for task, path in pred_paths.items()}

    summary = summarize(preds, tasks)
    write_json(out_dir / "failure_distribution.json", summary)

    selected = select_cases(preds, tasks, args.n_cases)
    case_manifests = [
        write_case(out_dir / "cases", idx, case)
        for idx, case in enumerate(selected, start=1)
    ]
    write_json(out_dir / "cases.json", case_manifests)

    with (out_dir / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "task", "reason", "task_id", "source", "domain", "pred", "gold"],
        )
        writer.writeheader()
        for c in case_manifests:
            writer.writerow({
                "case_id": c["case_id"],
                "task": c["task"],
                "reason": c["reason"],
                "task_id": c["task_id"],
                "source": c.get("source"),
                "domain": c.get("domain"),
                "pred": c.get("pred"),
                "gold": c.get("gold"),
            })

    lines = [
        "# Failure Analysis Bundle",
        "",
        f"- run: `{args.run_dir}`",
        f"- model: `{args.model}`",
        f"- split: `{args.split}`",
        "",
        "Open `index.html` for a visual overview. Per-case folders are under `cases/`.",
        "",
        "## Files",
        "",
        "- `failure_distribution.json`: aggregate failure counts and task accuracies.",
        "- `cases.csv` / `cases.json`: selected failure case metadata.",
        "- `cases/*/images/`: copied screenshots for each case.",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")
    write_index(out_dir, case_manifests, summary)

    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
