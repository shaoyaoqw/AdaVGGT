#!/usr/bin/env python3
"""Verify the vendored backend source trees against sources.lock.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
GENERATED_SUFFIXES = {".pyc", ".pyo", ".nbc", ".nbi"}


def _source_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or path.suffix in GENERATED_SUFFIXES:
            continue
        if relative.parts[0] == "weights" and relative.as_posix() != "weights/README.md":
            continue
        files.append(path)
    return sorted(files)


def tree_hash(root: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    files = _source_files(root)
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return len(files), digest.hexdigest()


def verify() -> dict:
    lock_path = HERE / "sources.lock.json"
    lock = json.loads(lock_path.read_text())
    rows = []
    for name, record in lock["backends"].items():
        root = PACKAGE_ROOT / record["path"]
        count, digest = tree_hash(root) if root.is_dir() else (0, None)
        problems = []
        if not root.is_dir():
            problems.append("missing directory")
        if root.is_symlink():
            problems.append("backend is a symlink")
        if count != int(record["vendored_file_count"]):
            problems.append(
                f"file count {count} != {record['vendored_file_count']}")
        if digest != record["vendored_tree_sha256"]:
            problems.append("tree SHA256 mismatch")
        rows.append({
            "backend": name,
            "path": str(root),
            "files": count,
            "tree_sha256": digest,
            "complete": not problems,
            "problems": problems,
        })
    return {
        "schema": "adavgtt_third_party_verify_v1",
        "complete": all(row["complete"] for row in rows),
        "rows": rows,
    }


def main() -> int:
    result = verify()
    print(json.dumps(result, indent=2))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
