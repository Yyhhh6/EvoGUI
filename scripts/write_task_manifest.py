"""Write a reproducibility manifest for existing task jsonl files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_DATA_ROOT = Path("data")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def task_ids_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            h.update(str(rec["task_id"]).encode())
            h.update(b"\n")
    return h.hexdigest()


def count_rows(path: Path) -> int:
    with path.open() as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--split", default="evogui_bench")
    p.add_argument("--seed", type=int, default=20260509)
    args = p.parse_args()

    paths = {
        "ordering": args.data_root / "tasks" / "ordering" / f"{args.split}.jsonl",
        "action_prediction": args.data_root / "tasks" / "action_prediction" / f"{args.split}.jsonl",
        "transition_pairwise": args.data_root / "tasks" / "transition" / f"{args.split}.pairwise.jsonl",
        "transition_one_of_n": args.data_root / "tasks" / "transition" / f"{args.split}.one_of_n.jsonl",
    }
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = {
        "split": args.split,
        "seed": args.seed,
        "derived_seeds": {
            "ordering": args.seed,
            "action_prediction": args.seed + 1,
            "transition_pairwise": args.seed + 2,
            "transition_one_of_n": args.seed + 3,
        },
        "paths": {k: str(v) for k, v in paths.items()},
        "counts": {k: count_rows(v) for k, v in paths.items()},
        "sha256": {k: sha256_file(v) for k, v in paths.items()},
        "task_id_sha256": {k: task_ids_sha256(v) for k, v in paths.items()},
    }
    out = args.data_root / "results" / "metrics" / f"{args.split}.task_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
