"""Accounting and durable state for the owner-approved #152 baseline."""

from ctypes import c_float
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile


TRAJECTORIES = 4
MIN_PASSAGES = 8
SAVE_INTERVAL = 5
LEARNING_RATE = 3e-5
COMPOSITE_PREFIX = "base_model.model.model.language_model.layers."
TEXT_PREFIX = "base_model.model.model.layers."


def validate_target(target, attempts, rate):
    if (type(target) is not int or target < 30 or target % SAVE_INTERVAL
            or type(attempts) is not int or attempts < target or float(rate) != LEARNING_RATE):
        raise ValueError("Use >=30 completed updates in multiples of five, a bounded attempt limit, and 3e-5")


def validate_attempt_position(attempts, rows):
    # Halo's pinned RepeatSampler does not record a later epoch's shuffle state.
    if type(rows) is not int or attempts > rows // MIN_PASSAGES:
        raise ValueError("Keep resumed production attempts within the first registered sampler pass")


def system_prompt_sha256(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty system prompt")
    return sha256(text.encode("utf-8")).hexdigest()


def teacher_prompt_sha256(records):
    prompts = set()
    for row in records:
        first, *later = row["messages"]
        if first["role"] != "system" or any(turn["role"] == "system" for turn in later):
            raise ValueError("Each SFT record must use the same single system prompt")
        prompts.add(system_prompt_sha256(first["content"]))
    if len(prompts) != 1:
        raise ValueError("SFT teacher must use one frozen system prompt")
    return prompts.pop()


def sampled_passages(inputs):
    ids = []
    for row in inputs:
        record = row["record"]
        if isinstance(record, str):
            record = json.loads(record)
        ids.append((record["id"], record["source"], record.get("provenance", {}).get("family_id")))
    return ids


def summarize_groups(rows, trajectories=TRAJECTORIES):
    """Use the pinned Halo mask: float32 reward spread <= 1e-6 or fewer than two valid rows."""
    if len(rows) % trajectories:
        raise ValueError("A sampled passage group straddled the rank boundary")
    groups = []
    for start in range(0, len(rows), trajectories):
        group = rows[start:start + trajectories]
        identities = {tuple(row[0]) for row in group}
        if len(identities) != 1:
            raise ValueError("Halo supplied different sampled passage IDs in one group")
        rewards = [c_float(reward).value for _, valid, reward in group if valid]
        if not all(math.isfinite(reward) for reward in rewards):
            raise ValueError("Halo supplied a nonfinite valid environment reward")
        spread = c_float(max(rewards) - min(rewards)).value if rewards else None
        groups.append({"passage": next(iter(identities)), "valid": len(rewards), "spread": spread,
                       "degenerate": len(rewards) < 2 or spread <= c_float(1e-6).value})
    return groups


def account(history, attempt, groups, changed, skip_reason=None, *, trajectories=TRAJECTORIES):
    if attempt != len(history) + 1:
        raise ValueError("Trainer attempt counter disagrees with the durable journal")
    distinct = {group["passage"][0] for group in groups}
    if changed and skip_reason:
        disposition = "unexpected_weight_change"
    elif not changed:
        disposition = skip_reason or "unchanged_weights"
    elif len(groups) != MIN_PASSAGES or len(distinct) != MIN_PASSAGES:
        disposition = "insufficient_distinct_passages"
    else:
        disposition = "completed"
    window = ([group for row in history[-64:] for group in row["groups"]] + groups)[-64:]
    completed = sum(row["disposition"] == "completed" for row in history) + (disposition == "completed")
    dropped = sum(group["degenerate"] for group in window)
    return {"step": attempt, "completed": completed, "disposition": disposition, "groups": groups,
            "distinct_passages": len(distinct),
            "incomplete_groups": sum(group["valid"] < trajectories for group in groups),
            "degenerate_group_rate": sum(group["degenerate"] for group in groups) / len(groups) if groups else None,
            "rolling_groups": len(window), "rolling_degenerate_groups": dropped,
            "rolling_degenerate_group_rate": dropped / len(window) if window else None,
            "inspect_ties": len(window) == 64 and 3 * dropped >= len(window)}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require_composite_adapter(path, *, allow_text=False):
    """Read the safetensors header only; the pinned PEFT loader still verifies tensors and shapes."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 2 <= size <= 1_048_576:
            raise ValueError("Invalid or oversized Qwen adapter header")
        header = stream.read(size)
    if len(header) != size:
        raise ValueError("Truncated Qwen adapter header")
    parsed = json.loads(header)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a safetensors tensor map")
    keys = parsed.keys() - {"__metadata__"}
    prefixes = (COMPOSITE_PREFIX, TEXT_PREFIX) if allow_text else (COMPOSITE_PREFIX,)
    if not keys or not any(all(key.startswith(prefix) for key in keys) for prefix in prefixes):
        raise ValueError("Expected a uniform supported Qwen language-model namespace on every adapter tensor")


def inventory(directory):
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p != directory / "production.json"}


def require_state(files):
    if not {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "scheduler.pt",
            "rng_state_0.pth", "rng_state_1.pth"} <= files.keys():
        raise ValueError("Checkpoint lacks trainer, scheduler or two-rank RNG state")
    if not ({"optimizer.pt", "optimizer.bin"} & files.keys() or
            "optimizer_meta.pt" in files and sum(p.startswith("optimizer_shard_") for p in files) >= 2):
        raise ValueError("Checkpoint lacks optimizer state")


def publish(checkpoint, output, history, pins, save_adapter):
    """Publish a full checkpoint and replay adapter together under the completed-update number."""
    require_composite_adapter(checkpoint / "adapter_model.safetensors")
    last = history[-1]
    step = last["completed"]
    destination = output / f"checkpoint-{step}"
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=output, prefix=".checkpoint-") as work:
        stage = Path(work) / "snapshot"
        shutil.copytree(checkpoint, stage)
        replay = Path(work) / "adapter"
        if not save_adapter(checkpoint, replay):
            raise ValueError("Expected a trained LoRA adapter")
        receipt = json.loads((replay / "receipt.json").read_text())
        (stage / "receipt.json").write_text(json.dumps({**receipt, "step": step}) + "\n")
        files = inventory(stage)
        require_state(files)
        if json.loads((stage / "trainer_state.json").read_text())["global_step"] != last["step"]:
            raise ValueError("Trainer state has a different attempt counter")
        (stage / "production.json").write_text(json.dumps({
            "history": history, "pins": pins, "files": files,
        }, allow_nan=False) + "\n")
        stage.rename(destination)


def verify_resume(path, pins):
    require_composite_adapter(path / "adapter_model.safetensors")
    manifest = json.loads((path / "production.json").read_text())
    files = manifest["files"]
    require_state(files)
    last = manifest["history"][-1]
    if (manifest["pins"] != pins or files != inventory(path) or last["disposition"] != "completed"
            or last["completed"] % SAVE_INTERVAL
            or json.loads((path / "trainer_state.json").read_text())["global_step"] != last["step"]):
        raise ValueError("Resume requires an intact checkpoint for the same corpus, parent and worker bundle")
    return manifest


def review_outcome(parent, candidate, unresolved):
    if any(type(n) is not int or n < 0 for n in (parent, candidate, unresolved)):
        raise ValueError("Expected nonnegative scripture review counts")
    if candidate > parent:
        return "scripture_regression"
    if unresolved:
        return "source_review_required"
    return "pass"


def verify_review(path, plan, last):
    if digest(path) != plan["checkpoint_review_sha256"]:
        raise ValueError("Checkpoint review receipt digest mismatch")
    receipt = json.loads(path.read_bytes())
    expected = {"backend": "Kimi-K3.1-Pro + source anchor", "checkpoint_sha256": plan["resume_sha256"],
                "parent_sha256": plan["parent_sha256"], "system_prompt_sha256": plan["system_prompt_sha256"],
                "corpus_sha256": plan["corpus_sha256"], "step": last["completed"],
                "outcome": "pass"}
    evidence = ("input_sha256", "kimi_verdicts_sha256", "serving_gate_sha256")
    if (any(receipt.get(key) != value for key, value in expected.items())
            or any(not re.fullmatch(r"[0-9a-f]{64}", receipt.get(key, "")) for key in evidence)
            or review_outcome(receipt["parent_exposures"], receipt["candidate_exposures"],
                              receipt["unresolved"]) != "pass"):
        raise ValueError("Resume requires a passing reload and scripture review for this exact milestone")
    return receipt


def run_pins():
    if plan := os.environ.get("CAPTION_STOCK_PLAN"):
        settings = json.loads(Path(plan).read_bytes())
        return {**settings["pins"], **{key: settings[key] for key in ("step_zero_sha256", "inspection_sha256")}}
    pins = {key: os.environ[key] for key in ("CAPTION_EXPANDED_CORPUS_SHA256", "CAPTION_WARM_SHA256",
                                            "CAPTION_PARENT_CONFIG_SHA256", "CAPTION_V3_CODE_SHA256",
                                            "CAPTION_SYSTEM_PROMPT_SHA256")}
    if examples := os.environ.get("CAPTION_TOOL_EXAMPLES_SHA256"):
        pins["CAPTION_TOOL_EXAMPLES_SHA256"] = examples
    return pins
