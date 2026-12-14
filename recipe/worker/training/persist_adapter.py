"""Persist changed PEFT adapters and digest receipts in private storage."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open


def save_adapter(checkpoint, output):
    weights = checkpoint / "adapter_model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as adapter:
        b_norms = [
            float(adapter.get_tensor(name).float().norm())
            for name in adapter.keys()
            if "lora_B" in name
        ]
    if not any(value > 0 for value in b_norms):
        print("CAPTION_ADAPTER_UNCHANGED", checkpoint.name, flush=True)
        return False

    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "step": int(checkpoint.name.removeprefix("checkpoint-")),
        "nonzero_b_factors": sum(value > 0 for value in b_norms),
        "total_b_factors": len(b_norms),
        "maximum_b_norm": max(b_norms),
        "files": {},
    }
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        target = output / name
        shutil.copyfile(checkpoint / name, target)
        with target.open("rb") as stream:
            receipt["files"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("CAPTION_DURABLE_ADAPTER", json.dumps(receipt), flush=True)
    return True


if __name__ == "__main__":
    location = Path(sys.argv[1])
    if not list(location.glob("checkpoint-*/receipt.json")):
        raise SystemExit("No changed publisher checkpoint was persisted")
