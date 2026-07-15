"""Build the paper-facing EvoGUI-Bench split and plot distributions.

The script writes a non-destructive split named ``evogui_bench`` by default:

  data/tasks/ordering/evogui_bench.jsonl
  data/tasks/action_prediction/evogui_bench.jsonl
  data/tasks/transition/evogui_bench.pairwise.jsonl
  data/tasks/transition/evogui_bench.one_of_n.jsonl

It keeps source transitions unique where possible. For naturally rare strata
such as ``select`` actions, it uses every available example and allocates the
remaining budget to the larger strata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_trajectories  # noqa: E402
from src.data.trajectory import ACTION_HAS_VALUE, ACTION_VOCAB, Trajectory  # noqa: E402
from src.utils import load_yaml  # noqa: E402


Record = dict[str, Any]


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_record_key(rec: Record) -> str:
    return str(rec.get("task_id") or _stable_json(rec))


def _stable_traj_key(t: Trajectory) -> tuple[str, str, str]:
    return (t.source or "", t.domain or "", t.traj_id)


def _write_jsonl_stable(path: Path, records: Iterable[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


def _valid_screen(path: str) -> bool:
    return "MISSING" not in path


def _balanced_quotas(counts: dict[str | int, int], n: int) -> dict[str | int, int]:
    """Allocate n examples as evenly as the available pool allows."""
    if sum(counts.values()) < n:
        raise ValueError(f"Not enough candidates for {n} rows: {counts}")

    remaining = set(counts)
    quotas: dict[str | int, int] = {k: 0 for k in counts}
    left = n
    while remaining:
        target = left // len(remaining)
        extra = left % len(remaining)
        exhausted = [k for k in remaining if counts[k] <= target]
        if exhausted:
            for k in exhausted:
                quotas[k] = counts[k]
                left -= counts[k]
                remaining.remove(k)
            continue
        ordered = sorted(remaining, key=str)
        for idx, k in enumerate(ordered):
            quotas[k] = target + (1 if idx < extra else 0)
        break
    return quotas


def _round_robin_take(
    records: list[Record],
    n: int,
    key_fn: Callable[[Record], str],
    rng: random.Random,
) -> list[Record]:
    buckets: dict[str, list[Record]] = defaultdict(list)
    for rec in records:
        buckets[key_fn(rec) or "unknown"].append(rec)
    for bucket in buckets.values():
        bucket.sort(key=_stable_record_key)
        rng.shuffle(bucket)

    keys = sorted(buckets)
    rng.shuffle(keys)
    out: list[Record] = []
    while keys and len(out) < n:
        next_keys: list[str] = []
        for key in keys:
            bucket = buckets[key]
            if bucket:
                out.append(bucket.pop())
                if len(out) >= n:
                    break
            if bucket:
                next_keys.append(key)
        keys = next_keys
    return out


def _shuffled_options(rng: random.Random) -> list[str]:
    options = list(ACTION_VOCAB)
    rng.shuffle(options)
    return options


def _ordering_index_sets(
    n_screens: int,
    k: int,
    rng: random.Random,
    max_sets: int = 48,
) -> list[tuple[int, ...]]:
    seen: set[tuple[int, ...]] = set()

    def add(indices: Iterable[int]) -> None:
        idx = tuple(sorted(set(indices)))
        if len(idx) == k:
            seen.add(idx)

    if n_screens < k:
        return []

    # Canonical long-range sample.
    step = (n_screens - 1) / (k - 1) if k > 1 else 1
    add(round(i * step) for i in range(k))

    # Local adjacent windows from the beginning, middle, and end.
    starts = {0, max(0, (n_screens - k) // 2), max(0, n_screens - k)}
    for s in starts:
        add(range(s, s + k))

    # Random temporal subsets add diversity beyond the original even-only split.
    attempts = 0
    while len(seen) < max_sets and attempts < max_sets * 8:
        attempts += 1
        add(rng.sample(range(n_screens), k))
    return sorted(seen)


def build_ordering_balanced(
    trajectories: list[Trajectory],
    n: int,
    seed: int,
) -> list[Record]:
    rng = random.Random(seed)
    k_values = [3, 4, 5]
    quotas = _balanced_quotas({k: n for k in k_values}, n)
    selected: list[Record] = []

    for k in tqdm(k_values, desc="build T1 ordering", unit="k"):
        candidates: list[Record] = []
        seen_ids: set[str] = set()
        for t in tqdm(
            trajectories,
            desc=f"  scan k={k}",
            unit="traj",
            leave=False,
        ):
            if len(t.screens) < k or any(not _valid_screen(p) for p in t.screens):
                continue
            for indices in _ordering_index_sets(len(t.screens), k, rng):
                screens_in_order = [t.screens[i] for i in indices]
                perm = list(range(k))
                rng.shuffle(perm)
                screens_shuffled = [screens_in_order[i] for i in perm]
                true_order = [perm.index(i) for i in range(k)]
                idx_tag = "-".join(str(i) for i in indices)
                tid = f"ord1000::{t.traj_id}::k{k}::{idx_tag}"
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                candidates.append({
                    "task_id": tid,
                    "task": "ordering",
                    "source_traj": t.traj_id,
                    "source": t.source,
                    "domain": t.domain,
                    "instruction": t.instruction,
                    "k": k,
                    "screen_paths_shuffled": screens_shuffled,
                    "true_order": true_order,
                    "sample_indices": list(indices),
                })
        need = int(quotas[k])
        if len(candidates) < need:
            raise RuntimeError(f"T1 k={k} only has {len(candidates)} candidates; need {need}")
        selected.extend(_round_robin_take(candidates, need, lambda r: r["domain"], rng))

    rng.shuffle(selected)
    return selected[:n]


def build_action_balanced(
    trajectories: list[Trajectory],
    n: int,
    seed: int,
) -> list[Record]:
    rng = random.Random(seed)
    by_action: dict[str, list[Record]] = defaultdict(list)
    for t in tqdm(trajectories, desc="build T2 action pool", unit="traj"):
        for i, step in enumerate(t.steps):
            if step.action not in ACTION_VOCAB:
                continue
            if not (_valid_screen(t.screens[i]) and _valid_screen(t.screens[i + 1])):
                continue
            value = (step.action_args or {}).get("value")
            value = value.strip() if isinstance(value, str) else value
            value_required = step.action in ACTION_HAS_VALUE
            if value_required and not value:
                continue
            by_action[step.action].append({
                "task_id": f"act1000::{t.traj_id}::{i}",
                "task": "action_prediction",
                "source_traj": t.traj_id,
                "source": t.source,
                "domain": t.domain,
                "instruction": t.instruction,
                "screen_t": t.screens[i],
                "screen_tp1": t.screens[i + 1],
                "gold_action": step.action,
                "gold_value": value if value_required else None,
                "value_required": value_required,
                "options": _shuffled_options(rng),
            })

    quotas = _balanced_quotas({k: len(v) for k, v in by_action.items()}, n)
    selected: list[Record] = []
    for action, need in tqdm(quotas.items(), desc="sample T2 actions", unit="class"):
        selected.extend(
            _round_robin_take(by_action[str(action)], int(need), lambda r: r["domain"], rng)
        )
    rng.shuffle(selected)
    return selected[:n]


def _pos_pool(trajectories: list[Trajectory]) -> list[tuple[Trajectory, int]]:
    out = []
    for t in tqdm(trajectories, desc="build T3 positive pool", unit="traj", leave=False):
        for i in range(t.length):
            if _valid_screen(t.screens[i]) and _valid_screen(t.screens[i + 1]):
                out.append((t, i))
    return out


def _domain_index(trajectories: list[Trajectory]) -> dict[str, list[Trajectory]]:
    idx: dict[str, list[Trajectory]] = defaultdict(list)
    for t in tqdm(trajectories, desc="index domains", unit="traj", leave=False):
        idx[t.domain or "unknown"].append(t)
    for rows in idx.values():
        rows.sort(key=_stable_traj_key)
    return idx


def _mine_cross(
    rng: random.Random,
    trajectories: list[Trajectory],
    avoid_traj_id: str,
) -> str | None:
    trajectories = sorted(trajectories, key=_stable_traj_key)
    for _ in range(50):
        t = rng.choice(trajectories)
        if t.traj_id == avoid_traj_id:
            continue
        screen = rng.choice(t.screens)
        if _valid_screen(screen):
            return screen
    return None


def _long_skip_candidates(t: Trajectory, i: int, k_min: int, k_max: int) -> list[str]:
    j_min = i + k_min
    j_max = min(len(t.screens) - 1, i + k_max)
    if j_min > j_max:
        return []
    return [t.screens[j] for j in range(j_min, j_max + 1) if _valid_screen(t.screens[j])]


def _mine_semantic(
    rng: random.Random,
    domain_idx: dict[str, list[Trajectory]],
    t: Trajectory,
    pos_screen: str,
) -> str | None:
    cands = sorted(domain_idx.get(t.domain or "unknown", []), key=_stable_traj_key)
    for _ in range(50):
        cand_t = rng.choice(cands) if cands else None
        if cand_t is None or not cand_t.screens:
            continue
        screen = rng.choice(cand_t.screens)
        if _valid_screen(screen) and screen != pos_screen:
            return screen
    return None


def _transition_record(
    rng: random.Random,
    t: Trajectory,
    i: int,
    negs: list[tuple[str, str]],
    variant: str,
    task_id: str,
) -> Record:
    s_pos = t.screens[i + 1]
    cands = [s_pos] + [p for p, _ in negs]
    kinds = ["positive"] + [k for _, k in negs]
    order = list(range(len(cands)))
    rng.shuffle(order)
    return {
        "task_id": task_id,
        "task": "transition",
        "variant": variant,
        "source_traj": t.traj_id,
        "source": t.source,
        "domain": t.domain,
        "instruction": t.instruction,
        "screen_t": t.screens[i],
        "candidates": [cands[j] for j in order],
        "candidate_kinds": [kinds[j] for j in order],
        "label": order.index(0),
        "neg_kind": negs[0][1] if len(negs) == 1 else "mixed",
    }


def build_transition_pairwise_balanced(
    trajectories: list[Trajectory],
    n: int,
    seed: int,
    long_skip_min_k: int,
    long_skip_max_k: int,
) -> list[Record]:
    rng = random.Random(seed)
    pos = _pos_pool(trajectories)
    domain_idx = _domain_index(trajectories)
    kinds = ["cross_traj", "long_skip", "semantic_tempting"]
    quotas = _balanced_quotas({k: n for k in kinds}, n)
    selected: list[Record] = []

    for kind in tqdm(kinds, desc="build T3 pairwise", unit="kind"):
        candidates: list[Record] = []
        shuffled = list(pos)
        rng.shuffle(shuffled)
        for t, i in tqdm(
            shuffled,
            desc=f"  mine {kind}",
            unit="pos",
            leave=False,
        ):
            neg_paths: list[str] = []
            if kind == "cross_traj":
                for _ in range(2):
                    neg = _mine_cross(rng, trajectories, t.traj_id)
                    if neg:
                        neg_paths.append(neg)
            elif kind == "long_skip":
                neg_paths = _long_skip_candidates(t, i, long_skip_min_k, long_skip_max_k)
            else:
                for _ in range(2):
                    neg = _mine_semantic(rng, domain_idx, t, t.screens[i + 1])
                    if neg:
                        neg_paths.append(neg)

            for j, neg_path in enumerate(dict.fromkeys(neg_paths)):
                candidates.append(_transition_record(
                    rng,
                    t,
                    i,
                    [(neg_path, kind)],
                    "pairwise",
                    f"trn1000::{t.traj_id}::{i}::{kind}::{j}",
                ))
        need = int(quotas[kind])
        if len(candidates) < need:
            raise RuntimeError(f"T3 {kind} only has {len(candidates)} candidates; need {need}")
        selected.extend(_round_robin_take(candidates, need, lambda r: r["domain"], rng))

    rng.shuffle(selected)
    return selected[:n]


def build_transition_one_of_n_balanced(
    trajectories: list[Trajectory],
    n: int,
    seed: int,
    long_skip_min_k: int,
    long_skip_max_k: int,
) -> list[Record]:
    rng = random.Random(seed)
    pos = _pos_pool(trajectories)
    domain_idx = _domain_index(trajectories)
    candidates: list[Record] = []
    shuffled = list(pos)
    rng.shuffle(shuffled)

    for t, i in tqdm(shuffled, desc="build T3 one_of_n", unit="pos"):
        long_skips = _long_skip_candidates(t, i, long_skip_min_k, long_skip_max_k)
        if not long_skips:
            continue
        for j, long_skip in enumerate(long_skips[:4]):
            cross = _mine_cross(rng, trajectories, t.traj_id)
            semantic = _mine_semantic(rng, domain_idx, t, t.screens[i + 1])
            if not cross or not semantic:
                continue
            candidates.append(_transition_record(
                rng,
                t,
                i,
                [
                    (cross, "cross_traj"),
                    (long_skip, "long_skip"),
                    (semantic, "semantic_tempting"),
                ],
                "one_of_n",
                f"trn1000::{t.traj_id}::{i}::one_of_n::{j}",
            ))

    if len(candidates) < n:
        raise RuntimeError(f"T3 one_of_n only has {len(candidates)} candidates; need {n}")
    return _round_robin_take(candidates, n, lambda r: r["domain"], rng)


def _save_pie(counts: Counter, title: str, out_stem: Path) -> None:
    labels = [str(k) for k, _ in counts.most_common()]
    values = [v for _, v in counts.most_common()]
    use_legend = len(labels) > 5
    autopct = (lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "") if use_legend else "%1.1f%%"
    fig, ax = plt.subplots(figsize=(6.6 if use_legend else 5.2, 4.2))
    wedges, _, _ = ax.pie(
        values,
        labels=None if use_legend else labels,
        autopct=autopct,
        startangle=90,
        textprops={"fontsize": 9},
    )
    if use_legend:
        ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.axis("equal")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".png"), dpi=180)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def _save_pie_grid(
    panels: list[tuple[Counter, str]],
    out_stem: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (counts, title) in zip(axes.flat, panels):
        labels = [str(k) for k, _ in counts.most_common()]
        values = [v for _, v in counts.most_common()]
        use_legend = len(labels) > 5
        autopct = (lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "") if use_legend else "%1.1f%%"
        wedges, _, _ = ax.pie(
            values,
            labels=None if use_legend else labels,
            autopct=autopct,
            startangle=90,
            textprops={"fontsize": 8},
        )
        if use_legend:
            ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
        ax.axis("equal")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".png"), dpi=180)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def _top_with_other(counter: Counter, top_n: int = 10) -> Counter:
    top = Counter(dict(counter.most_common(top_n)))
    other = sum(counter.values()) - sum(top.values())
    if other:
        top["Other"] = other
    return top


def write_distribution_figures(
    ordering: list[Record],
    action: list[Record],
    transition_pairwise: list[Record],
    transition_one_of_n: list[Record],
    fig_dir: Path,
    *,
    split_name: str = "evogui_bench",
) -> dict[str, Any]:
    """Emit pie charts that summarize task balance + source coverage.

    File names are namespaced by ``split_name`` so exploratory builds do not
    overwrite the paper-facing ``evogui_bench`` artifacts.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    ordering_by_k = Counter(r["k"] for r in ordering)
    action_by_type = Counter(r["gold_action"] for r in action)
    transition_by_neg = Counter(r["neg_kind"] for r in transition_pairwise)
    one_of_n_candidate_kinds = Counter(
        kind
        for r in transition_one_of_n
        for kind in r["candidate_kinds"]
        if kind != "positive"
    )
    domains = Counter(
        (r.get("domain") or "unknown")
        for rows in (ordering, action, transition_pairwise)
        for r in rows
    )
    sources = Counter(
        (r.get("source") or "unknown")
        for rows in (ordering, action, transition_pairwise)
        for r in rows
    )
    # Per-task source breakdown — useful to verify the Mind2Web vs WebLINX
    # mix is roughly balanced inside each task, not just in aggregate.
    sources_per_task = {
        "T1": Counter(r.get("source") or "unknown" for r in ordering),
        "T2": Counter(r.get("source") or "unknown" for r in action),
        "T3": Counter(r.get("source") or "unknown" for r in transition_pairwise),
    }

    def stem(name: str) -> Path:
        return fig_dir / f"data_dist_{split_name}_{name}"
    _save_pie(ordering_by_k, "T1 ordering by k", stem("t1_k"))
    _save_pie(action_by_type, "T2 action types", stem("t2_action"))
    _save_pie(transition_by_neg, "T3 pairwise negative types", stem("t3_neg"))
    _save_pie(_top_with_other(domains), "Domains across T1/T2/T3", stem("domain"))
    _save_pie(sources, "Source dataset mix", stem("source"))
    _save_pie_grid(
        [
            (ordering_by_k, "T1 ordering by k"),
            (action_by_type, "T2 action types"),
            (transition_by_neg, "T3 pairwise negative types"),
            (_top_with_other(domains), "Domains across T1/T2/T3"),
        ],
        stem("overview"),
    )
    # Extra grid: per-task source breakdown.
    _save_pie_grid(
        [
            (sources, "All tasks: source mix"),
            (sources_per_task["T1"], "T1 source mix"),
            (sources_per_task["T2"], "T2 source mix"),
            (sources_per_task["T3"], "T3 source mix"),
        ],
        stem("source_overview"),
    )

    return {
        "ordering_by_k": dict(ordering_by_k),
        "action_by_type": dict(action_by_type),
        "transition_pairwise_by_neg_kind": dict(transition_by_neg),
        "transition_one_of_n_candidate_kinds": dict(one_of_n_candidate_kinds),
        "domain_top10_plus_other": dict(_top_with_other(domains)),
        "source_mix": dict(sources),
        "source_mix_per_task": {k: dict(v) for k, v in sources_per_task.items()},
    }


def _load_one_source(cfg: dict[str, Any], source: str) -> list[Trajectory]:
    """Load all eligible trajectories for a single source using the
    per-source defaults declared in ``configs/tasks.yaml``."""
    raw_dir = Path(cfg["sources"]["raw_dirs"][source])
    sd = cfg["sources"].get("screenshot_dirs", {}).get(source)
    screenshot_dir = Path(sd) if sd else None
    splits_key = f"{source}_default_splits"
    splits = cfg["sources"].get(splits_key)

    # Mind2Web stores screenshots inside parquet shards, so the first build
    # after moving DATA_ROOT must materialize PNGs. WebLINX screenshots already
    # live on disk next to replay.json, so metadata-only loading is enough.
    kwargs: dict[str, Any] = {
        "splits": splits,
        "metadata_only": source != "mind2web",
    }
    if screenshot_dir is not None:
        kwargs["screenshot_dir"] = screenshot_dir

    return load_trajectories(source, raw_dir=raw_dir, **kwargs)


def _load_combined(cfg: dict[str, Any], sources: list[str]) -> list[Trajectory]:
    """Load and concatenate trajectories from multiple sources, keeping them
    distinguishable through the ``Trajectory.source`` field set by each loader.
    """
    out: list[Trajectory] = []
    for src in tqdm(sources, desc="load sources", unit="source"):
        loaded = sorted(_load_one_source(cfg, src), key=_stable_traj_key)
        print(f"  loaded {len(loaded)} trajectories from source={src!r}")
        out.extend(loaded)
    return sorted(out, key=_stable_traj_key)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000, help="rows per task")
    parser.add_argument("--split-name", default="evogui_bench")
    parser.add_argument(
        "--source",
        default="mind2web",
        help=(
            "Source dataset(s). Either a single name (e.g. 'mind2web' or "
            "'weblinx') or comma / plus separated combo (e.g. "
            "'mind2web+weblinx') to mix sources before balanced sampling."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260509)
    parser.add_argument("--config", default=str(ROOT / "configs" / "tasks.yaml"))
    parser.add_argument("--fig-dir", default=str(ROOT / "paper" / "figures"))
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    # Parse the multi-source spec. We accept commas and pluses as separators
    # to be friendly to shell quoting ("mind2web+weblinx" doesn't need quotes).
    sources = [s for s in args.source.replace("+", ",").split(",") if s]
    unknown = [s for s in sources if s not in cfg["sources"]["raw_dirs"]]
    if unknown:
        raise SystemExit(
            f"Unknown source(s): {unknown}. "
            f"Available: {sorted(cfg['sources']['raw_dirs'])}"
        )
    print(f"=> loading {len(sources)} source(s): {sources}")

    trajectories = _load_combined(cfg, sources)
    if not trajectories:
        raise RuntimeError("No trajectories loaded")
    print(f"=> combined: {len(trajectories)} trajectories total")

    ordering = build_ordering_balanced(trajectories, args.n, args.seed)
    action = build_action_balanced(trajectories, args.n, args.seed + 1)
    transition_pairwise = build_transition_pairwise_balanced(
        trajectories,
        args.n,
        args.seed + 2,
        cfg["transition"]["long_skip_min_k"],
        cfg["transition"]["long_skip_max_k"],
    )
    transition_one_of_n = build_transition_one_of_n_balanced(
        trajectories,
        args.n,
        args.seed + 3,
        cfg["transition"]["long_skip_min_k"],
        cfg["transition"]["long_skip_max_k"],
    )

    paths = {
        "ordering": Path(cfg["ordering"]["out_dir"]) / f"{args.split_name}.jsonl",
        "action_prediction": Path(cfg["action_prediction"]["out_dir"]) / f"{args.split_name}.jsonl",
        "transition_pairwise": Path(cfg["transition"]["out_dir"]) / f"{args.split_name}.pairwise.jsonl",
        "transition_one_of_n": Path(cfg["transition"]["out_dir"]) / f"{args.split_name}.one_of_n.jsonl",
    }
    _write_jsonl_stable(paths["ordering"], ordering)
    _write_jsonl_stable(paths["action_prediction"], action)
    _write_jsonl_stable(paths["transition_pairwise"], transition_pairwise)
    _write_jsonl_stable(paths["transition_one_of_n"], transition_one_of_n)

    file_sha256 = {k: _sha256_file(v) for k, v in paths.items()}
    task_id_sha256 = {
        "ordering": hashlib.sha256(
            "\n".join(r["task_id"] for r in ordering).encode()
        ).hexdigest(),
        "action_prediction": hashlib.sha256(
            "\n".join(r["task_id"] for r in action).encode()
        ).hexdigest(),
        "transition_pairwise": hashlib.sha256(
            "\n".join(r["task_id"] for r in transition_pairwise).encode()
        ).hexdigest(),
        "transition_one_of_n": hashlib.sha256(
            "\n".join(r["task_id"] for r in transition_one_of_n).encode()
        ).hexdigest(),
    }

    summary = {
        "split": args.split_name,
        "n_per_task": args.n,
        "seed": args.seed,
        "derived_seeds": {
            "ordering": args.seed,
            "action_prediction": args.seed + 1,
            "transition_pairwise": args.seed + 2,
            "transition_one_of_n": args.seed + 3,
        },
        "paths": {k: str(v) for k, v in paths.items()},
        "sha256": file_sha256,
        "task_id_sha256": task_id_sha256,
        "counts": {
            "ordering": len(ordering),
            "action_prediction": len(action),
            "transition_pairwise": len(transition_pairwise),
            "transition_one_of_n": len(transition_one_of_n),
        },
        "distribution": write_distribution_figures(
            ordering,
            action,
            transition_pairwise,
            transition_one_of_n,
            Path(args.fig_dir),
            split_name=args.split_name,
        ),
        "sources": sources,
        "trajectory_fingerprint": hashlib.sha256(
            "\n".join(t.traj_id for t in trajectories).encode()
        ).hexdigest(),
        "trajectory_count": len(trajectories),
        "reproducibility": {
            "python": platform.python_version(),
            "script": str(Path(__file__).resolve()),
            "config": str(Path(args.config).resolve()),
            "deterministic_ordering": True,
        },
    }
    summary_path = Path(cfg["eval"]["metrics_dir"]) / f"{args.split_name}.data_distribution.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    task_manifest_path = Path(cfg["eval"]["metrics_dir"]) / f"{args.split_name}.task_manifest.json"
    task_manifest = {
        "split": args.split_name,
        "n_per_task": args.n,
        "seed": args.seed,
        "derived_seeds": summary["derived_seeds"],
        "paths": summary["paths"],
        "counts": summary["counts"],
        "sha256": file_sha256,
        "task_id_sha256": task_id_sha256,
        "trajectory_fingerprint": summary["trajectory_fingerprint"],
        "trajectory_count": summary["trajectory_count"],
    }
    task_manifest_path.write_text(
        json.dumps(task_manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
