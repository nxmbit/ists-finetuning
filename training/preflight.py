"""Check the shared inputs on the login node before requesting training GPUs."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from training.prepare_data import instructions_for, prepare


def check_model(model: str, revision: str | None) -> None:
    """Check that the cached checkpoint has its configuration and all weight shards."""
    directory = Path(model)
    if not directory.is_dir():
        from huggingface_hub import hf_hub_download

        config = hf_hub_download(model, "config.json", revision=revision, local_files_only=True)
        directory = Path(config).parent
    if not (directory / "config.json").is_file():
        raise ValueError(f"No config.json in {directory}")
    for weights in ("model.safetensors", "pytorch_model.bin"):
        index = directory / f"{weights}.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            if shards and all((directory / shard).stat().st_size for shard in shards):
                print(f"Found {len(shards)} weight shards in {directory}")
                return
        elif (directory / weights).is_file() and (directory / weights).stat().st_size:
            print(f"Found {directory / weights}")
            return
    raise ValueError(f"Missing model weights in {directory}")


def cached_kernel(repo: str, version: int) -> Path:
    """Resolve the CUDA build offline and detect interrupted downloads."""
    from kernels import install_kernel

    path = install_kernel(repo, version=version, backend="cuda", local_files_only=True)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    for filename in metadata.get("digest", {}).get("files", {}):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    return path


def prepare_kernel(repo: str, version: int) -> Path:
    """Fetch a missing build on the login node and verify the versioned cache entry."""
    from kernels import install_kernel

    try:
        return cached_kernel(repo, version)
    except (FileNotFoundError, ValueError):
        print(f"Installing {repo} v{version} in the shared kernel cache...", flush=True)
    install_kernel(repo, version=version, backend="cuda", local_files_only=False)
    return cached_kernel(repo, version)


def check_inputs(model: str, revision: str | None, chunks: str, hub_kernels: dict[str, int] | None) -> None:
    """Check cached inputs, stage optional kernels and put the worker in offline mode."""
    if not shutil.which("perl"):
        raise ValueError("Perl is required for validation")
    check_model(model, revision)
    instructions_for(chunks)
    train, validation, _ = prepare(chunks)
    print(f"Prepared {len(train)} training and {len(validation)} validation pairs")
    builds = {}
    for repo, version in (hub_kernels or {}).items():
        path = prepare_kernel(repo, version)
        builds[repo] = {"version": version, "snapshot": path.parent.parent.name, "variant": path.name}
        print(f"Cached kernel {repo} v{version}: {path}")
    os.environ["ISTS_KERNEL_BUILDS"] = json.dumps(builds)
    os.environ["USE_HUB_KERNELS"] = "1" if hub_kernels else "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
