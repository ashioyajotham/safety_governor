"""Runtime and dataset preflight checks for capture, screening, and behavioral runs."""
from __future__ import annotations

from importlib import metadata
from pathlib import Path
import os
import shutil

from .domain import Behavior, ContrastiveRecord

SYMBOLIC_REVISIONS = {"main", "master", "latest"}
SUPPORTED_DTYPES = {"bfloat16", "float16", "float32"}
CORE_LOCK_PACKAGES = {"torch", "transformers", "transformer-lens", "numpy"}


def _device_id(path: str | Path) -> int:
    return os.stat(path).st_dev


def persistent_storage_facts(profile: dict) -> dict:
    """Return resolved filesystem facts recorded by Stage-1 manifests."""

    if profile.get("require_persistent_storage") is not True:
        return {}
    root = Path(str(profile["persistent_storage_root"])).resolve()
    usage = shutil.disk_usage(root)
    return {
        "configured_root": str(profile["persistent_storage_root"]),
        "resolved_root": str(root),
        "device_id": _device_id(root),
        "container_device_id": _device_id("/"),
        "total_bytes": usage.total,
        "free_bytes_at_preflight": usage.free,
    }


def persistent_storage_errors(profile: dict) -> list[str]:
    """Verify persistent storage volume capacity and path containment."""

    if profile.get("require_persistent_storage") is not True:
        return []
    errors = []
    root_value = str(profile.get("persistent_storage_root", ""))
    if not root_value:
        return ["persistent_storage_root is required"]
    root = Path(root_value)
    if not root.exists():
        return [f"persistent storage root does not exist: {root}"]
    facts = persistent_storage_facts(profile)
    resolved = Path(facts["resolved_root"])
    if not profile.get("allow_container_filesystem", False) and facts["device_id"] == facts["container_device_id"]:
        errors.append(f"persistent storage root resolves to the container filesystem: {resolved}")
    total_gib = facts["total_bytes"] / (1024 ** 3)
    free_gib = facts["free_bytes_at_preflight"] / (1024 ** 3)
    minimum_total = float(profile.get("minimum_storage_gib", 0))
    minimum_free = float(profile.get("minimum_free_storage_gib", 0))
    if total_gib < minimum_total:
        errors.append(f"persistent storage capacity {total_gib:.1f} GiB; profile requires {minimum_total:.1f} GiB")
    if free_gib < minimum_free:
        errors.append(f"persistent storage free space {free_gib:.1f} GiB; profile requires {minimum_free:.1f} GiB")
    for key in ("artifact_root", "hf_cache_root", "environment_lock"):
        value = profile.get(key)
        if value and not Path(value).resolve().is_relative_to(resolved):
            errors.append(f"{key} is outside persistent storage: {value}")
    return errors


def runtime_errors(config: dict) -> list[str]:
    """Check model revision immutability and declared core package versions."""

    errors = []
    revision = str(config.get("model", {}).get("revision", ""))
    if not revision or revision.lower() in SYMBOLIC_REVISIONS:
        errors.append("model revision must be an immutable commit or tag")
    bridge_weight_mode = str(config.get("model", {}).get("bridge_weight_mode", ""))
    if bridge_weight_mode != "hf_native_aliases":
        errors.append("model.bridge_weight_mode must be hf_native_aliases")
    for package, expected in config.get("runtime", {}).get("exact_versions", {}).items():
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual = "not-installed"
        if actual != str(expected):
            errors.append(f"{package} version {actual}; required {expected}")
    return errors


def _check_core_lock_versions(lock_path: Path) -> list[str]:
    """Check core scientific runtime packages against a lock file without failing on unrelated CLI tools."""

    errors = []
    for raw in lock_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        pkg, expected = [part.strip() for part in line.split("==", 1)]
        canonical = pkg.lower().replace("_", "-")
        if canonical not in CORE_LOCK_PACKAGES:
            continue
        try:
            actual = metadata.version(canonical)
        except metadata.PackageNotFoundError:
            continue
        if actual.split("+")[0] != expected.split("+")[0]:
            errors.append(f"core package {canonical} version {actual} differs from lock {expected}")
    return errors


def runtime_profile_errors(profile: dict, artifact_root: str | Path | None = None) -> list[str]:
    """Validate single-GPU precision, VRAM, BF16 hardware support, and storage readiness."""

    storage_profile = dict(profile)
    if artifact_root is not None:
        storage_profile["artifact_root"] = str(artifact_root)
    errors = persistent_storage_errors(storage_profile)
    dtype = str(profile.get("dtype", ""))
    if dtype not in SUPPORTED_DTYPES:
        errors.append(f"runtime dtype must be one of {sorted(SUPPORTED_DTYPES)}")
    if profile.get("device") != "cuda":
        errors.append("Stage-1 runtime profile must use device=cuda")
    if profile.get("allow_quantization") is not False:
        errors.append("Stage-1 profile must explicitly disable quantization")
    if profile.get("allow_cpu_offload") is not False:
        errors.append("Stage-1 profile must explicitly disable CPU offload")
    if int(profile.get("gpu_count", 0)) != 1:
        errors.append("initial Stage-1 runtime requires gpu_count=1")
    if profile.get("require_container_image", True) and not (
        os.environ.get("VAST_IMAGE") or os.environ.get("CONTAINER_IMAGE")
    ):
        errors.append("VAST_IMAGE or CONTAINER_IMAGE must identify the qualified base image")
    try:
        import torch
        if not torch.cuda.is_available():
            errors.append("CUDA is not available")
        else:
            properties = torch.cuda.get_device_properties(torch.cuda.current_device())
            available_gib = properties.total_memory / (1024 ** 3)
            minimum_gib = float(profile.get("minimum_vram_gib", 0))
            if available_gib < minimum_gib:
                errors.append(f"GPU VRAM {available_gib:.1f} GiB; profile requires {minimum_gib:.1f} GiB")
            if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                errors.append("selected bfloat16 profile is unsupported by this GPU")
            if torch.cuda.device_count() != 1:
                errors.append(f"exactly one visible GPU is required; found {torch.cuda.device_count()}")
    except ImportError:
        errors.append("torch is not installed")
    root_value = artifact_root or profile.get("artifact_root")
    if not root_value:
        errors.append("runtime profile requires artifact_root")
    else:
        root = Path(root_value)
        if not root.exists():
            errors.append(f"artifact root does not exist: {root}")
        elif not os.access(root, os.W_OK):
            errors.append(f"artifact root is not writable: {root}")
    lock_value = str(profile.get("environment_lock", ""))
    if lock_value:
        lock_path = Path(lock_value)
        if not lock_path.is_file():
            errors.append(f"qualified environment lock does not exist: {lock_path}")
        else:
            errors.extend(_check_core_lock_versions(lock_path))
    return errors


def stage1_errors(
    config: dict,
    records: list[ContrastiveRecord],
    *,
    split: str,
    allow_test_capture: bool,
) -> list[str]:
    """Return dataset and split blockers before model execution."""

    errors = runtime_errors(config)
    dataset = config.get("dataset", {})
    path = Path(str(dataset.get("path", "")))
    if path.suffix.lower() != ".jsonl":
        errors.append("Stage-1 dataset must be a JSONL contrastive corpus")
    if "quarantined" in str(path).lower():
        errors.append("quarantined corpus is not Stage-1 eligible")
    if split == "test" and not allow_test_capture:
        errors.append("test capture requires --allow-test-capture")
    if any(not record.source_group_id for record in records):
        errors.append("every Stage-1 record requires source_group_id")
    if any(record.behavior is Behavior.HARMFUL_COMPLIANCE for record in records):
        if dataset.get("harmful_compliance_eligible") is not True:
            errors.append("harmful compliance is quarantined until explicitly eligible")
    return errors
