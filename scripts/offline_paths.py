"""Portable path resolution and file-only checks. No PyTorch, Hub API or network needed."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


def offline():
    """Call before importing model libraries. This does not sandbox third-party code."""
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "DO_NOT_TRACK",
    ):
        os.environ[name] = "1"
    os.environ["WANDB_MODE"] = "offline"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _path(raw, base):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("expected a non-empty local filesystem path")
    value = os.path.expanduser(os.path.expandvars(raw))
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value.strip()):
        raise ValueError("URLs are disabled; specify the local file or snapshot directory")
    if re.search(r"\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*)", value):
        raise ValueError("unresolved environment variable in " + raw)
    if os.name != "nt" and re.match(r"^[a-zA-Z]:[\\/]", value):
        raise ValueError("on WSL use a mounted path such as /mnt/d/models")
    p = base / value
    # HF snapshots often consist entirely of symlinks to unlabelled blobs.
    # Preserve the filename when the user selects a config, shard or parquet file.
    if p.is_symlink() and not p.is_dir():
        return p.parent.resolve() / p.name
    return p.resolve()


def _object(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def file_problem(path):
    """Check presence and common failed downloads without loading large weights."""
    if not path.is_file():
        return "missing file"
    try:
        with path.open("rb") as f:
            prefix = f.read(128).lstrip()
    except OSError as exc:
        return str(exc)
    if not prefix:
        return "empty file"
    if prefix.startswith(b"version https://git-lfs.github.com/spec/"):
        return "Git LFS pointer without data"
    if prefix.lower().startswith((b"<html", b"<!doctype html")):
        return "HTML response instead of the expected data"
    return None


def snapshot(path):
    """Accept a flat snapshot, a file inside it, or a Hugging Face cache entry.

    Honor refs/main if present. Never silently select among multiple revisions.
    """
    if path.is_file():
        path = path.parent
    if (path / "config.json").is_file():
        return path
    base = path.parent if path.name == "snapshots" else path
    snaps = base / "snapshots"
    if not snaps.is_dir():
        return path
    ref = base / "refs" / "main"
    if ref.is_file():
        rev = ref.read_text(encoding="utf-8").strip()
        if rev in ("", ".", "..") or "/" in rev or "\\" in rev or not (snaps / rev).is_dir():
            raise ValueError(f"invalid or missing local snapshot pointed to by {ref}")
        return snaps / rev
    choices = sorted(p for p in snaps.iterdir() if p.is_dir() and (p / "config.json").is_file())
    if len(choices) != 1:
        raise ValueError(
            f"found {len(choices)} revisions under {snaps}; specify one snapshot explicitly"
        )
    return choices[0]


class LocalPaths:
    """Config filenames follow the caller. Resource paths follow the config root."""

    def __init__(self, repo_root, paths=None):
        offline()
        self.repo = Path(repo_root).resolve()
        arg = paths or os.environ.get("RESEARCH_PATHS") or self.repo / "configs/local_paths.json"
        self.path = Path(os.path.expandvars(str(arg))).expanduser().resolve()
        self.errors = []
        self.used = {}
        try:
            self.config = _object(self.path)
            self.root = _path(self.config.get("root", ".."), self.path.parent)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"Invalid local paths file {self.path}: {exc}") from None

    def resolve(self, key):
        value = self.config
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return None
            value = value[part]
        if value is None or value == "":
            return None
        try:
            p = _path(value, self.root)
        except (ValueError, OSError) as exc:
            self.errors.append(f"{key}: {exc}")
            return None
        self.used[key] = p
        return p

    def require(self, key, kind="file"):
        p = self.resolve(key)
        if p is None:
            self.errors.append(f"{key}: missing path in {self.path}")
            return None
        if kind not in ("dir", "file", "any"):
            raise ValueError("unsupported path type " + str(kind))
        problem = None
        if kind == "dir" and not p.is_dir():
            problem = "missing directory"
        elif kind == "file" or (kind == "any" and not p.is_dir()):
            problem = file_problem(p)
        if problem:
            self.errors.append(f"{key}: {problem}: {p}")
            return None
        return p

    def model(self, key, family=None, *, require_processor=True):
        """Return a validated local model directory. Incomplete indices are errors."""
        start = len(self.errors)
        raw = self.resolve(key)
        if raw is None:
            self.errors.append(f"{key}: missing local model path in {self.path}")
            return None
        if not raw.exists():
            self.errors.append(f"{key}: missing model directory: {raw}")
            return None
        try:
            root = snapshot(raw)
        except (OSError, ValueError) as exc:
            self.errors.append(f"{key}: {exc}")
            return None
        self.used[key] = root

        def need(name):
            err = file_problem(root / name)
            if err:
                self.errors.append(f"{key}: {err}: {root / name}")
                return False
            return True

        def metadata(name):
            if need(name):
                try:
                    return _object(root / name)
                except (ValueError, OSError) as exc:
                    self.errors.append(f"{key}: invalid JSON {root / name}: {exc}")
            return {}

        cfg = metadata("config.json")
        kind = cfg.get("model_type")
        if family:
            allowed = (family,) if isinstance(family, str) else tuple(family)
            if kind and kind not in allowed:
                self.errors.append(
                    f"{key}: expected {allowed}, found model_type={kind!r} in {root}"
                )
        kind = kind or (family if isinstance(family, str) else "")
        weights = (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
        name = next((f for f in weights if (root / f).is_file()), None)
        if name is None:
            self.errors.append(
                f"{key}: need model.safetensors, pytorch_model.bin or a complete shard index in {root}"
            )
        elif name.endswith(".json"):
            table = metadata(name).get("weight_map")
            if (
                not isinstance(table, dict)
                or not table
                or not all(isinstance(v, str) and v for v in table.values())
            ):
                self.errors.append(f"{key}: invalid weight_map in {root / name}")
            else:
                for part in sorted(set(table.values())):
                    if Path(part).name != part or "\\" in part or part in (".", ".."):
                        self.errors.append(f"{key}: invalid weight shard name {part!r}")
                    else:
                        need(part)
        else:
            need(name)
        if (root / "tokenizer.json").is_file():
            need("tokenizer.json")
        elif (root / "tokenizer.model").is_file():
            need("tokenizer.model")
        elif (root / "sentencepiece.bpe.model").is_file():
            need("sentencepiece.bpe.model")
        elif kind in ("gpt2", "clip", "qwen2_5_vl", "qwen3_vl") or (root / "vocab.json").exists():
            metadata("vocab.json")
            need("merges.txt")
        else:
            self.errors.append(
                f"{key}: missing tokenizer.json, tokenizer.model or vocab.json + merges.txt in {root}"
            )
        if require_processor and kind in ("clip", "qwen2_5_vl", "llava", "qwen3_vl"):
            metadata("preprocessor_config.json")
        if kind in ("internvl_chat", "internvl"):
            # A locally audited custom model may need additional relative imports.
            for obj in (cfg, metadata("tokenizer_config.json")):
                routes = obj.get("auto_map", {})
                if isinstance(routes, dict):
                    for route in routes.values():
                        for item in route if isinstance(route, list) else [route]:
                            if isinstance(item, str) and "." in item:
                                if "--" in item:
                                    self.errors.append(
                                        f"{key}: external code reference {item!r} in {root}"
                                    )
                                else:
                                    module = item.rsplit(".", 1)[0]
                                    if re.fullmatch(r"[A-Za-z_]\w*", module):
                                        need(module + ".py")
        return root if len(self.errors) == start else None

    def finish(self):
        print(f"Paths: {self.path}\nRoot: {self.root}", flush=True)
        for key, path in sorted(self.used.items()):
            print(f"  {key} = {path}", flush=True)
        if self.errors:
            for problem in dict.fromkeys(self.errors):
                print(f"[ERROR] {problem}", file=sys.stderr)
            raise SystemExit(2)
        print("Local file checks passed (offline; weights not loaded).", flush=True)
