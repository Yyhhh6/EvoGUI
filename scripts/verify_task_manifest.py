"""Verify task jsonl files against the reproducibility manifest."""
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--split", default="evogui_bench")
    args = p.parse_args()

    manifest = args.data_root / "results" / "metrics" / f"{args.split}.task_manifest.json"
    if not manifest.exists():
        manifest = args.data_root / "results" / "metrics" / f"{args.split}.data_distribution.json"
    data = json.loads(manifest.read_text())
    if "sha256" not in data:
        raise RuntimeError(
            f"{manifest} does not contain sha256. Run scripts/write_task_manifest.py first."
        )
    paths = {
        "ordering": args.data_root / "tasks" / "ordering" / f"{args.split}.jsonl",
        "action_prediction": args.data_root / "tasks" / "action_prediction" / f"{args.split}.jsonl",
        "transition_pairwise": args.data_root / "tasks" / "transition" / f"{args.split}.pairwise.jsonl",
        "transition_one_of_n": args.data_root / "tasks" / "transition" / f"{args.split}.one_of_n.jsonl",
    }

    ok = True
    for key, path in paths.items():
        actual = sha256_file(path)
        expected = data.get("sha256", {}).get(key)
        status = "OK" if actual == expected else "MISMATCH"
        print(f"{status} {key}: {actual}")
        ok = ok and actual == expected
    if not ok:
        raise SystemExit(1)
    print(f"verified split={args.split} seed={data.get('seed')} data_root={args.data_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
