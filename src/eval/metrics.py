"""Per-task and aggregate metrics."""
from __future__ import annotations

from collections import defaultdict
from typing import Any


# ───────── T1 Ordering ─────────

def ordering_exact_accuracy(preds: list[list[int] | None], golds: list[list[int]]) -> float:
    if not preds:
        return 0.0
    correct = sum(1 for p, g in zip(preds, golds) if p is not None and p == g)
    return correct / len(preds)


def kendall_tau(p: list[int], g: list[int]) -> float:
    """Normalized Kendall's τ (1 = identical, -1 = reversed)."""
    n = len(p)
    if n < 2:
        return 1.0
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = (p[i] - p[j]) * (g[i] - g[j])
            if a > 0:
                concordant += 1
            elif a < 0:
                discordant += 1
    total = n * (n - 1) // 2
    return (concordant - discordant) / total if total else 1.0


def mean_kendall_tau(
    preds: list[list[int] | None], golds: list[list[int]]
) -> float:
    if not preds:
        return 0.0
    vals = [
        kendall_tau(p, g) for p, g in zip(preds, golds) if p is not None
    ]
    return sum(vals) / len(vals) if vals else 0.0


# ───────── T2 Action prediction ─────────

def action_top1(preds: list[str | None], golds: list[str]) -> float:
    if not preds:
        return 0.0
    return sum(1 for p, g in zip(preds, golds) if p == g) / len(preds)


def per_class_recall(preds: list[str | None], golds: list[str]) -> dict[str, float]:
    by_class: dict[str, list[int]] = defaultdict(list)
    for p, g in zip(preds, golds):
        by_class[g].append(int(p == g))
    return {k: sum(v) / len(v) for k, v in by_class.items() if v}


def _norm_value(s: Any) -> str:
    if s is None:
        return ""
    return " ".join(str(s).strip().lower().split())


def value_match_metrics(
    records: list[dict[str, Any]]
) -> dict[str, float]:
    """Typed-text / selected-option grading.

    - exact_match: normalized string equality
    - substring: gold ⊂ pred or pred ⊂ gold (lenient lower-bound)
    - joint_acc: action correct AND (value correct if required)

    Computed only over records where `value_required=True`.
    """
    sub = [r for r in records if r.get("value_required")]
    n = len(sub)
    if n == 0:
        return {"value_required_n": 0}
    em = 0
    sm = 0
    joint = 0
    n_action_only = 0
    n_action_only_correct = 0
    for r in records:
        action_ok = (r.get("pred") == r.get("gold"))
        if not r.get("value_required"):
            n_action_only += 1
            n_action_only_correct += int(action_ok)
            continue
        gv = _norm_value(r.get("gold_value"))
        pv = _norm_value(r.get("pred_value"))
        v_em = bool(gv) and gv == pv
        v_sm = bool(gv) and bool(pv) and (gv in pv or pv in gv)
        em += int(v_em)
        sm += int(v_sm)
        joint += int(action_ok and v_em)
    out = {
        "value_required_n": n,
        "value_exact_match": em / n,
        "value_substring": sm / n,
        "joint_acc_value_required": joint / n,
    }
    if n_action_only:
        out["action_only_acc"] = n_action_only_correct / n_action_only
    return out


# ───────── T3 Impossible transition ─────────

def transition_accuracy(preds: list[int | None], golds: list[int]) -> float:
    if not preds:
        return 0.0
    return sum(1 for p, g in zip(preds, golds) if p == g) / len(preds)


def pairwise_accuracy(preds: list[int | None], golds: list[int]) -> float:
    """Same as transition_accuracy but explicit for the 2-AFC case."""
    return transition_accuracy(preds, golds)


def accuracy_by(
    preds: list[int | None], golds: list[int], keys: list[Any]
) -> dict[Any, float]:
    grp: dict[Any, list[int]] = defaultdict(list)
    for p, g, k in zip(preds, golds, keys):
        grp[k].append(int(p == g))
    return {k: sum(v) / len(v) for k, v in grp.items() if v}


# ───────── Aggregate summary ─────────

def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-task headline metrics from a list of prediction records.

    Each record must have: `task`, `pred`, `gold` (and task-specific extras
    such as `neg_kind`, `k`, `skip_distance`).
    """
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r)

    summary: dict[str, Any] = {"n_total": len(records)}

    if "ordering" in by_task:
        recs = by_task["ordering"]
        summary["ordering"] = {
            "n": len(recs),
            "exact_accuracy": ordering_exact_accuracy(
                [r["pred"] for r in recs], [r["gold"] for r in recs]
            ),
            "mean_kendall_tau": mean_kendall_tau(
                [r["pred"] for r in recs], [r["gold"] for r in recs]
            ),
        }

    if "action_prediction" in by_task:
        recs = by_task["action_prediction"]
        ap = {
            "n": len(recs),
            "top1": action_top1(
                [r["pred"] for r in recs], [r["gold"] for r in recs]
            ),
            "per_class_recall": per_class_recall(
                [r["pred"] for r in recs], [r["gold"] for r in recs]
            ),
        }
        ap.update(value_match_metrics(recs))
        # Headline single-number: "joint" = action correct AND
        # (value correct when required), averaged over ALL T2 instances.
        n_joint_correct = 0
        for r in recs:
            action_ok = r.get("pred") == r.get("gold")
            if r.get("value_required"):
                v_ok = _norm_value(r.get("gold_value")) == _norm_value(
                    r.get("pred_value")
                ) and bool(r.get("gold_value"))
                n_joint_correct += int(action_ok and v_ok)
            else:
                n_joint_correct += int(action_ok)
        ap["joint_top1"] = n_joint_correct / max(len(recs), 1)
        summary["action_prediction"] = ap

    if "transition" in by_task:
        recs = by_task["transition"]
        preds = [r["pred"] for r in recs]
        golds = [r["gold"] for r in recs]
        summary["transition"] = {
            "n": len(recs),
            "accuracy": transition_accuracy(preds, golds),
            "by_neg_kind": accuracy_by(
                preds, golds, [r.get("neg_kind", "unknown") for r in recs]
            ),
            "by_variant": accuracy_by(
                preds, golds, [r.get("variant", "unknown") for r in recs]
            ),
        }

    # Headline number: forward−inverse gap.
    # For T2 we now use `joint_top1` (action + value) so the
    # comparison stays meaningful: a 80% trivial-click baseline can't inflate
    # the inverse number anymore.
    if "transition" in summary and "action_prediction" in summary:
        fw = summary["transition"]["accuracy"]
        iw_joint = summary["action_prediction"]["joint_top1"]
        iw_action_only = summary["action_prediction"]["top1"]
        summary["forward_inverse_gap"] = iw_joint - fw
        summary["forward_inverse_gap_action_only"] = iw_action_only - fw

    return summary
