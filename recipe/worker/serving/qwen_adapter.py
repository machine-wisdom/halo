"""Prepare a Qwen PEFT adapter for the full-model namespace used by vLLM."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sys

TEXT = "base_model.model.model.layers."
FULL = "base_model.model.model.language_model.layers."
WEIGHTS = "adapter_model.safetensors"


def prepare(source, target):
    """Return the original native adapter or a private copy with only its keys renamed."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights = source / WEIGHTS
    with safe_open(weights, framework="pt", device="cpu") as reader:
        keys = reader.keys()
        if keys and all(key.startswith(FULL) for key in keys):
            return source
        if not keys or not all(key.startswith(TEXT) for key in keys):
            raise ValueError("Unrecognized or mixed Qwen adapter namespaces")
        renamed = {FULL + key[len(TEXT):]: reader.get_tensor(key) for key in keys}
        metadata = reader.metadata()
        target.mkdir(mode=0o700)
        shutil.copyfile(source / "adapter_config.json", target / "adapter_config.json")
        save_file(renamed, target / WEIGHTS, metadata=metadata)

    with weights.open("rb") as original, (target / WEIGHTS).open("rb") as served:
        print(json.dumps({"adapter_source_sha256": file_digest(original, "sha256").hexdigest(),
                          "adapter_served_sha256": file_digest(served, "sha256").hexdigest(),
                          "remapped_tensor_count": len(keys)}), file=sys.stderr)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.target))
