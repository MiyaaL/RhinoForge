#!/usr/bin/env python3
"""Generate the auditable source/package binding for a RhinoForge build.

Run this only after the final clean native rebuild and after assembling the
``rpu_backend`` package directory.  The output deliberately contains no time or
host fields, so identical source and package bytes produce identical JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


SCHEMA = "rhinoforge-build-identity-v1"
MANIFEST_NAME = "rhinoforge_build_identity.json"
SOURCE_UNTRACKED_ROOTS = frozenset({
    "cmake", "docs", "examples", "include", "kernels", "knowledge",
    "python", "runtime", "scripts", "src", "tests", "tools",
})
SOURCE_UNTRACKED_SUFFIXES = frozenset({
    ".c", ".cc", ".cmake", ".cpp", ".cxx", ".h", ".hpp", ".inc",
    ".json", ".md", ".py", ".rc", ".sh", ".toml", ".txt", ".yaml",
    ".yml",
})


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def source_untracked_path(name: str) -> bool:
    path = Path(name)
    return (
        (bool(path.parts) and path.parts[0] in SOURCE_UNTRACKED_ROOTS)
        or path.suffix.lower() in SOURCE_UNTRACKED_SUFFIXES
    )


def _git_command(root: Path, *arguments: str) -> list[str]:
    # Candidate validation runs under the board lease as root while the reviewed
    # worktree is user-owned.  Scope the exception to this one exact repository;
    # never mutate global Git configuration.
    return [
        "git", "-c", f"safe.directory={root}", "-C", str(root), *arguments,
    ]


def source_identity(root: Path | str) -> dict:
    root = Path(root).resolve(strict=True)
    git_environment = dict(os.environ)
    git_environment["GIT_OPTIONAL_LOCKS"] = "0"
    tracked = subprocess.check_output(
        _git_command(root, "ls-files", "-z", "--cached"),
        env=git_environment,
    ).decode().split("\0")
    untracked = subprocess.check_output(
        _git_command(root, "ls-files", "-z", "--others", "--exclude-standard"),
        env=git_environment,
    ).decode().split("\0")
    names = tracked + [name for name in untracked if source_untracked_path(name)]
    rows = []
    for name in sorted(set(filter(None, names))):
        path = root / name
        if path.is_symlink():
            rows.append((name, "symlink", os.readlink(path)))
        elif path.is_file():
            rows.append((name, "file", sha256(path)))
        else:
            rows.append((name, "missing", None))
    return {
        "root": str(root),
        "head": subprocess.check_output(
            _git_command(root, "rev-parse", "HEAD"),
            text=True,
            env=git_environment,
        ).strip(),
        "workspace_sha256": json_hash(rows),
        "file_count": len(rows),
        "status": subprocess.check_output(
            _git_command(root, "status", "--short"),
            text=True,
            env=git_environment,
        ).splitlines(),
    }


def python_source_identity(root: Path | str) -> dict:
    root = Path(root).resolve(strict=True)
    rows = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        if path.is_symlink():
            raise RuntimeError(f"Python package identity rejects symlinks: {path}")
        rows.append((path.relative_to(root).as_posix(), sha256(path)))
    if not rows:
        raise RuntimeError(f"Python package contains no .py sources: {root}")
    return {
        "file_count": len(rows),
        "tree_sha256": json_hash(rows),
        "files": dict(rows),
    }


def make_manifest(source_root: Path, package_dir: Path,
                  native_extension: Path) -> dict:
    source_root = source_root.resolve(strict=True)
    package_dir = package_dir.resolve(strict=True)
    native_extension = native_extension.resolve(strict=True)
    if package_dir not in native_extension.parents:
        raise RuntimeError(
            f"native extension must be inside package directory: {native_extension}"
        )
    source = source_identity(source_root)
    if source["status"]:
        raise RuntimeError(
            "RhinoForge source worktree must be clean before build identity "
            f"generation: {source['status']}"
        )
    source_python = python_source_identity(source_root / "python/rpu_backend")
    package_python = python_source_identity(package_dir)
    if package_python != source_python:
        raise RuntimeError(
            "assembled rpu_backend Python sources differ from the final worktree"
        )
    return {
        "schema": SCHEMA,
        "rhinoforge_source": {
            "head": source["head"],
            "workspace_sha256": source["workspace_sha256"],
            "file_count": source["file_count"],
            "status": source["status"],
        },
        "native_extension": {
            "relative_path": native_extension.relative_to(package_dir).as_posix(),
            "sha256": sha256(native_extension),
        },
        "python_sources": source_python,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--native-extension", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = make_manifest(
            args.source_root, args.package_dir, args.native_extension
        )
        destination = args.package_dir.resolve(strict=True) / MANIFEST_NAME
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
