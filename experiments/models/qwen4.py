"""Qwen4 checkpoint adapter. Only import the three pinned local processor files."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

from .download import check, manifest


def _load_processor_files(folder: Path):
    check(folder, "35b", metadata=True, quiet=True)
    prefix = "streamrua_pinned_qwen4"
    package = types.ModuleType(prefix)
    package.__path__ = []
    sys.modules[prefix] = package
    for name in ("encoding_qwen4", "tokenization_qwen4", "processing_qwen4"):
        source = folder / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"{prefix}.{name}", source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        setattr(package, name, module)
        # This also avoids accepting a stray bytecode file from a model mirror.
        data = source.read_bytes()
        if (
            hashlib.sha256(data).hexdigest()
            != manifest("35b")["files"][source.name]["sha256"]
        ):
            raise ValueError("Processor changed after integrity check")
        exec(compile(data, str(source), "exec"), module.__dict__)
    return package


def processor_at(folder):
    from transformers import Qwen2VLImageProcessor, Qwen3VLVideoProcessor

    folder = Path(folder)
    custom = _load_processor_files(folder)
    cfg = json.loads((folder / "processor_config.json").read_text())
    tok = custom.tokenization_qwen4.Qwen4Tokenizer.from_pretrained(
        folder, local_files_only=True
    )
    return custom.processing_qwen4.Qwen4VLProcessor(
        image_processor=Qwen2VLImageProcessor.from_dict(cfg["image_processor"]),
        tokenizer=tok,
        video_processor=Qwen3VLVideoProcessor.from_dict(cfg["video_processor"]),
    )


def cpu_model(threads, folder=None):
    """Diagnostic use only, with no GPU or real-time constraints."""
    import torch
    import transformers
    from .download import default_dir
    from .identity import Profile
    from .moe import load

    profile = Profile("35b")
    path = Path(folder or default_dir(profile.key))
    if transformers.__version__ != "5.26.0":
        raise RuntimeError("Use experiments/models/setup.sh for the Qwen4 environment")
    check(path, profile.key, quiet=True)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    processor = processor_at(path)
    model = load(path, cpu=True)
    info = dict(
        model=profile.name,
        weights_sha256=profile.sha256,
        device="cpu",
        dtype=str(model.dtype),
        torch=torch.__version__,
        transformers=transformers.__version__,
        threads=threads,
    )
    return model, processor, info
