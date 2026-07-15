"""Collect image assets referenced by task jsonl files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_DATA_ROOT = Path("data")


IMAGE_KEYS = {
    "screen_t",
    "screen_tp1",
    "screen_paths_shuffled",
    "candidates",
    "history_screens",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_image_paths(obj: Any):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in IMAGE_KEYS:
                yield from iter_image_paths(value)
            elif isinstance(value, (dict, list)):
                yield from iter_image_paths(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from iter_image_paths(item)
    elif isinstance(obj, str) and obj.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        yield obj


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--split", default="evogui_bench")
    args = p.parse_args()

    task_paths = [
        args.data_root / "tasks" / "ordering" / f"{args.split}.jsonl",
        args.data_root / "tasks" / "action_prediction" / f"{args.split}.jsonl",
        args.data_root / "tasks" / "transition" / f"{args.split}.pairwise.jsonl",
        args.data_root / "tasks" / "transition" / f"{args.split}.one_of_n.jsonl",
    ]
    assets: set[Path] = set()
    for task_path in task_paths:
        if not task_path.exists():
            raise FileNotFoundError(task_path)
        for rec in read_jsonl(task_path):
            for raw_path in iter_image_paths(rec):
                path = Path(raw_path)
                if not path.is_absolute():
                    path = args.data_root / path
                assets.add(path)

    rel_assets: list[str] = []
    missing: list[str] = []
    sha256: dict[str, str] = {}
    data_root = args.data_root.resolve()
    for path in sorted(assets, key=lambda pth: str(pth)):
        if not path.exists():
            missing.append(str(path))
            continue
        rel = path.resolve().relative_to(data_root).as_posix()
        rel_assets.append(rel)
        sha256[rel] = sha256_file(path)

    out_dir = args.data_root / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    list_path = out_dir / f"{args.split}.asset_files.txt"
    manifest_path = out_dir / f"{args.split}.asset_manifest.json"
    list_path.write_text("\n".join(rel_assets) + "\n")
    manifest = {
        "split": args.split,
        "data_root": str(args.data_root),
        "asset_count": len(rel_assets),
        "missing_count": len(missing),
        "missing": missing,
        "asset_files_txt": str(list_path),
        "sha256": sha256,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(manifest_path)
    print(f"assets={len(rel_assets)} missing={len(missing)}")
    if missing:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
