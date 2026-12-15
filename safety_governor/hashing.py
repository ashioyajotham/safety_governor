"""Canonical SHA-256 digests, atomic JSON/JSONL persistence, and config parsing."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


def file_sha256(path: str | Path) -> str:
    """Return a streaming SHA-256 hex digest for a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    """Hash a JSON-compatible object using deterministic compact serialization."""

    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_write_json(path: str | Path, value: object) -> None:
    """Atomically write a formatted JSON file via fsync + rename."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], *, overwrite: bool = False) -> None:
    """Atomically write newline-delimited JSON records."""

    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"artifact already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read non-empty JSONL lines from disk."""

    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _parse_scalar(token: str) -> Any:
    text = token.strip()
    if text == "" or text in {"null", "~"}:
        return None
    if text in {"true", "True"}:
        return True
    if text in {"false", "False"}:
        return False
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [] if not inner else [_parse_scalar(part) for part in inner.split(",")]
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in inner.split(","):
            k, _, v = part.partition(":")
            out[k.strip()] = _parse_scalar(v)
        return out
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _minimal_yaml_load(text: str) -> Any:
    """Fallback YAML subset parser (mappings, lists, inline dicts/lists) when PyYAML is absent."""

    stripped = text.strip()
    if not stripped:
        return None
    if stripped[0] in "{[":
        return json.loads(stripped)
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        clean = raw.split("#", 1)[0].rstrip()
        if clean.strip():
            lines.append((len(clean) - len(clean.lstrip(" ")), clean.strip()))
    if not lines:
        return {}

    def parse_block(index: int, indent: int) -> tuple[Any, int]:
        if lines[index][1].startswith("- "):
            items: list[Any] = []
            while index < len(lines):
                cur_indent, content = lines[index]
                if cur_indent < indent or not content.startswith("- "):
                    break
                if cur_indent > indent:
                    raise ValueError(f"unexpected YAML list indentation: {content}")
                item_body = content[2:].strip()
                index += 1
                if item_body.startswith("{") or ":" not in item_body:
                    items.append(_parse_scalar(item_body))
                else:
                    k, _, v = item_body.partition(":")
                    entry: dict[str, Any] = {}
                    v = v.strip()
                    if v:
                        entry[k.strip()] = _parse_scalar(v)
                    elif index < len(lines) and lines[index][0] > cur_indent:
                        child, index = parse_block(index, lines[index][0])
                        entry[k.strip()] = child
                    else:
                        entry[k.strip()] = None
                    if index < len(lines) and lines[index][0] > cur_indent:
                        more, index = parse_block(index, lines[index][0])
                        if isinstance(more, dict):
                            entry.update(more)
                    items.append(entry)
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(lines):
            cur_indent, content = lines[index]
            if cur_indent < indent:
                break
            if cur_indent > indent:
                raise ValueError(f"unexpected YAML indentation: {content}")
            key, _, rest = content.partition(":")
            key = key.strip()
            rest = rest.strip()
            index += 1
            if rest:
                mapping[key] = _parse_scalar(rest)
            elif index < len(lines) and lines[index][0] > cur_indent:
                child, index = parse_block(index, lines[index][0])
                mapping[key] = child
            else:
                mapping[key] = None
        return mapping, index

    parsed, _ = parse_block(0, lines[0][0])
    return parsed


def load_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON mapping file."""

    raw_text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        loaded = yaml.safe_load(raw_text)
    except ImportError:
        loaded = _minimal_yaml_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"configuration root must be a mapping: {path}")
    return loaded
