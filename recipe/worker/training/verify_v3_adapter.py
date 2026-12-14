"""Freeze a persisted v3 adapter and rehearse it on authorized offline input."""

import argparse
from collections import Counter
from contextlib import contextmanager, suppress
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving.qwen_adapter import prepare as prepare_qwen_adapter
from full_source_index import INDEX_NAME, MANIFEST_NAME, open_full_index
from offline_caption import CaptionSession, MAX_TURNS, PROMPT
from passage_run import RejectRedirects, request, tools
from training.caption_episode_v3 import load_packet
from training.v3_recipe import MODEL_REVISION as BASE_REVISION, TRUNCATION_STOP


BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
VLLM_VERSION = "0.32.0"
STOCK_ALIAS = "caption-stock"
ADAPTER_ALIAS = "caption-adapter"
ADAPTER_FILES = {"adapter_config.json", "adapter_model.safetensors"}
REQUEST_SETTINGS = {"temperature": 0, "seed": 20261208, "max_tokens": 1024, "stream": False}
SERVER_SETTINGS = (
    "--tensor-parallel-size", "1", "--max-model-len", "8192", "--max-num-seqs", "1",
    "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.85",
    "--dtype", "bfloat16", "--generation-config", "vllm", "--no-enable-prefix-caching",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
    "--enable-lora", "--max-lora-rank", "64",
)


class CheckpointError(ValueError):
    """A stable update's local or mounted persistence artifact failed verification."""


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def byte_digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def read_updates(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    previous = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid update record")
        step, rate = row.get("step"), row.get("truncation_rate")
        measured = type(rate) in (int, float) and 0 <= rate <= 1
        terminal_missing_rate = (
            rate is None and row.get("stable") is False
            and row.get("action") == "stop_missing_update_metrics"
        )
        if (
            type(step) is not int or step <= previous
            or type(row.get("completed")) is not bool or type(row.get("stable")) is not bool
            or not (measured or terminal_missing_rate)
            or not isinstance(row.get("action"), str)
        ):
            raise ValueError("Invalid update record or non-increasing update step")
        previous = step
    return rows, byte_digest(raw)


def checkpoint_candidates(rows):
    stop = next(
        (row["step"] for row in rows
         if row["truncation_rate"] is not None and row["truncation_rate"] >= TRUNCATION_STOP),
        None,
    )
    eligible = [
        row for row in rows
        if row["completed"] and row["stable"] and row["truncation_rate"] is not None
        and row["truncation_rate"] < TRUNCATION_STOP
        and (stop is None or row["step"] < stop)
    ]
    return sorted(eligible, key=lambda row: row["step"], reverse=True), stop


def inspect_tensors(path):
    import torch
    from safetensors import SafetensorError, safe_open

    norms = []
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                if tensor.numel() == 0 or not torch.isfinite(tensor).all().item():
                    raise CheckpointError("invalid_adapter_tensor")
                if "lora_B" in name:
                    norms.append(float(tensor.float().norm()))
    except SafetensorError as error:
        raise CheckpointError("invalid_safetensors") from error
    if not norms or not any(value > 0 for value in norms):
        raise CheckpointError("adapter_not_changed")
    if not all(map(math.isfinite, norms)):
        raise CheckpointError("invalid_adapter_tensor_norm")
    return len(norms), sum(value > 0 for value in norms), max(norms)


def verify_checkpoint(root, step):
    path = root / f"checkpoint-{step}"
    try:
        receipt_raw = (path / "receipt.json").read_bytes()
        receipt = json.loads(receipt_raw)
        if (
            not isinstance(receipt, dict) or type(receipt.get("step")) is not int
            or receipt["step"] != step or not isinstance(receipt.get("files"), dict)
            or set(receipt["files"]) != ADAPTER_FILES
        ):
            raise CheckpointError("invalid_checkpoint_receipt")
        for filename, expected in sorted(receipt["files"].items()):
            if not isinstance(expected, str) or file_digest(path / filename) != expected:
                raise CheckpointError("persisted_file_digest_mismatch")
        config = json.loads((path / "adapter_config.json").read_bytes())
        if (
            not isinstance(config, dict) or config.get("peft_type") != "LORA"
            or type(config.get("r")) is not int or not 1 <= config["r"] <= 64
        ):
            raise CheckpointError("invalid_adapter_config")
        total, nonzero, maximum = inspect_tensors(path / "adapter_model.safetensors")
    except FileNotFoundError as error:
        raise CheckpointError("missing_checkpoint_artifact") from error
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError("unreadable_checkpoint_artifact") from error
    expected_max = receipt.get("maximum_b_norm")
    if (
        type(receipt.get("total_b_factors")) is not int
        or type(receipt.get("nonzero_b_factors")) is not int
        or total != receipt["total_b_factors"] or nonzero != receipt["nonzero_b_factors"]
        or type(expected_max) not in (int, float)
        # Float32 L2 reductions differ across worker and reader CPU builds.
        # File digests and finite/nonzero tensor counts still match exactly.
        or not math.isclose(maximum, expected_max, rel_tol=1e-4, abs_tol=0)
    ):
        raise CheckpointError("adapter_tensors_do_not_match_receipt")
    return {
        "step": step, "directory": path.name, "files": receipt["files"],
        "receipt_sha256": byte_digest(receipt_raw), "rank": config["r"],
        "total_b_factors": total, "nonzero_b_factors": nonzero, "maximum_b_norm": expected_max,
    }


def select_checkpoint(root, rows):
    candidates, stop = checkpoint_candidates(rows)
    result = {
        "schema_version": 1, "policy": "highest verified completed stable update before truncation stop",
        "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "truncation_stop_rate": TRUNCATION_STOP, "truncation_stop_step": stop,
        "eligible_steps": [row["step"] for row in candidates], "rejected": [], "selected": None,
    }
    for row in candidates:
        step = row["step"]
        try:
            result["selected"] = verify_checkpoint(root, step)
        except CheckpointError as error:
            result["rejected"].append({"step": step, "reason": str(error)})
        else:
            result["selected_update"] = {
                key: row[key] for key in ("step", "completed", "stable", "truncation_rate", "action")
            }
            break
    return result


def verify_local_base(directory):
    """Bind a local Hub snapshot or local download metadata to the pinned model revision."""
    directory = directory.resolve()
    index_file = directory / "model.safetensors.index.json"
    shard_index = json.loads(index_file.read_bytes())
    weights = set(shard_index["weight_map"].values())
    if not weights or any(not isinstance(name, str) or Path(name).name != name for name in weights):
        raise ValueError("Invalid local base model shard index")
    names = sorted(weights | {
        index_file.name, "config.json", "tokenizer.json", "tokenizer_config.json",
    })
    if any(not (directory / name).is_file() for name in names):
        raise ValueError("Local base model snapshot is incomplete")
    hub_path = directory.parent.parent.name, directory.parent.name, directory.name
    if hub_path == ("models--Qwen--Qwen3.6-35B-A3B", "snapshots", BASE_REVISION):
        binding = "pinned_hub_cache_snapshot"
    else:
        cache = directory / ".cache" / "huggingface" / "download"
        for name in names:
            try:
                with (cache / f"{name}.metadata").open(encoding="utf-8") as stream:
                    revision = stream.readline().strip()
            except FileNotFoundError as error:
                raise ValueError("Local base is missing Hub revision evidence") from error
            if revision != BASE_REVISION:
                raise ValueError("Local base download metadata has a different revision")
        binding = "pinned_hub_local_download"
    return {
        "model": BASE_MODEL, "revision": BASE_REVISION, "binding": binding,
        "config_sha256": file_digest(directory / "config.json"),
        "tokenizer_sha256": file_digest(directory / "tokenizer.json"),
        "shard_index_sha256": file_digest(index_file), "weight_shards": len(weights),
    }


def inference_request(alias, messages):
    return {
        **REQUEST_SETTINGS, "model": alias, "messages": messages,
        "tools": tools(True), "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": False},
    }


def protected_output(path):
    path = path.resolve()
    if any((directory / ".git").is_file() or (directory / ".git/HEAD").is_file()
           for directory in (path, *path.parents)):
        raise ValueError("Training verification captures need protected output outside Git")
    path.mkdir(mode=0o700)
    return path


def write_protected(path, value):
    raw = encoded_json(value)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(raw)
    return byte_digest(raw)


def vllm_version(executable):
    result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=30, check=True)
    version = re.search(r"(?<![.\d])" + re.escape(VLLM_VERSION) + r"(?![.\d])", result.stdout + result.stderr)
    if not version:
        raise ValueError("The local vLLM runtime does not match the pinned serving version")
    return version.group()


def await_engine(process, port, model, roots):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RejectRedirects())
    deadline = time.monotonic() + 540
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ValueError("Fresh vLLM process exited before serving both models")
        try:
            with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                models = {row["id"]: row for row in json.load(response)["data"]}
        except OSError:
            time.sleep(2)
            continue
        expected = {STOCK_ALIAS: model, **roots}
        if any(alias not in models or Path(models[alias]["root"]).resolve() != path.resolve()
               for alias, path in expected.items()):
            raise ValueError("Fresh vLLM catalogue does not bind every expected model root")
        return
    raise ValueError("Fresh vLLM did not become ready in time")


@contextmanager
def fresh_engine(executable, model, checkpoint, template, output, *, extra_adapters=None, matched_logits=False):
    with TemporaryDirectory(prefix="qwen-serving-adapters-") as work:
        sources = {ADAPTER_ALIAS: checkpoint, **(extra_adapters or {})}
        roots = {alias: prepare_qwen_adapter(path, Path(work) / alias) for alias, path in sources.items()}
        with _serve_roots(executable, model, roots, template, output, matched_logits) as port:
            yield port


@contextmanager
def _serve_roots(executable, model, roots, template, output, matched_logits):
    with socket.socket() as local:
        local.bind(("127.0.0.1", 0))
        port = local.getsockname()[1]
    adapters = [
        json.dumps({"name": alias, "path": str(path), "base_model_name": STOCK_ALIAS})
        for alias, path in roots.items()
    ]
    args = [
        executable, "serve", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", STOCK_ALIAS, *SERVER_SETTINGS, "--chat-template", str(template),
        "--lora-modules", *adapters,
    ]
    if matched_logits:
        args.extend(("--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                     "--max-cpu-loras", str(len(adapters))))
    env = {
        **os.environ, "VLLM_USE_V2_MODEL_RUNNER": "0", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    fd = os.open(output / "engine.log", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as log:
        with subprocess.Popen(args, stdout=log, stderr=log, env=env, start_new_session=True) as process:
            try:
                await_engine(process, port, model, roots)
                yield port
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def capture_arm(port, alias, index, words):
    requests = []

    def translate(messages):
        response = request(port, inference_request(alias, messages))
        if response.get("model") != alias:
            raise ValueError("vLLM response did not identify the requested model arm")
        [choice] = response["choices"]
        requests.append({"model": alias, "finish_reason": choice.get("finish_reason"),
                         "usage": response.get("usage", {})})
        return choice["message"]

    capture = CaptionSession(index).process(words, translate)
    return {"requests": requests, "capture": capture}


def rehearsal(args):
    selection_raw = args.selection.read_bytes()
    selection = json.loads(selection_raw)
    selected = selection.get("selected")
    if (
        selection.get("schema_version") != 1 or selection.get("base_model") != BASE_MODEL
        or selection.get("base_revision") != BASE_REVISION or not isinstance(selected, dict)
        or type(selected.get("step")) is not int or selected["step"] < 1
    ):
        raise ValueError("Selection does not bind a verified checkpoint and the pinned base")
    adapter = verify_checkpoint(args.checkpoint_root, selected["step"])
    if adapter != selected:
        raise ValueError("Selected adapter changed after persistence verification")
    model = args.model_dir.resolve()
    checkpoint = (args.checkpoint_root / adapter["directory"]).resolve()
    base = verify_local_base(model)
    version = vllm_version(args.vllm)
    episodes, packet = load_packet(args.packet)
    available = [episode for episode in episodes if episode["id"] == args.episode_id]
    if len(available) != 1:
        raise ValueError("Expected a single assigned training or validation episode")
    [episode] = available
    manifest = json.loads((args.bundle / MANIFEST_NAME).read_bytes())
    if (
        manifest.get("index_filename") != INDEX_NAME
        or manifest.get("index_sha256") != episode.get("source_index_sha256")
    ):
        raise ValueError("Assigned passage and full bilingual index digests differ")
    index = open_full_index(args.bundle / INDEX_NAME, manifest["index_sha256"])
    words = episode["arabic"].split()
    if not words:
        raise ValueError("Expected a nonempty assigned offline passage")
    template = args.template.resolve()
    settings = {
        "scope": "fresh stock and adapter offline loading rehearsal",
        "base": base, "vllm_version": version,
        "adapter_step": adapter["step"],
        "adapter_weights_sha256": adapter["files"]["adapter_model.safetensors"],
        "selection_sha256": byte_digest(selection_raw),
        "source_index_sha256": index.digest,
        "prompt_sha256": file_digest(PROMPT), "chat_template_sha256": file_digest(template),
        "native_tools_sha256": byte_digest(encoded_json(tools(True))),
        "locale": "indexed publisher Arabic",
        "episode_id_sha256": byte_digest(episode["id"].encode()),
        "indexed_arabic_sha256": byte_digest(episode["arabic"].encode()),
        "episode_split": episode["split"], "episode_source": episode["source"],
        **packet,
        "server_flags": list(SERVER_SETTINGS), "vllm_v2_model_runner": False,
        "requests": REQUEST_SETTINGS, "reasoning": False, "max_turns_per_attempt": MAX_TURNS,
        "arms": {"stock": STOCK_ALIAS, "adapter": ADAPTER_ALIAS},
    }
    output = protected_output(args.output)
    summary = {"settings_sha256": write_protected(output / "settings.json", settings),
               "checkpoint_step": adapter["step"], "arms": {}}
    with fresh_engine(args.vllm, model, checkpoint, template, output) as port:
        for arm, alias in settings["arms"].items():
            data = capture_arm(port, alias, index, words)
            capture = data["capture"]
            summary["arms"][arm] = {
                "model": alias, "capture_sha256": write_protected(output / f"{arm}.json", data),
                "served_model_requests": len(data["requests"]),
                "tool_receipts": len(capture["receipts"]),
                "record_statuses": dict(Counter(row["status"] for row in capture["records"])),
                "attempt_statuses": [row["status"] for row in capture["attempts"]],
            }
    summary["adapter_weights_sha256"] = adapter["files"]["adapter_model.safetensors"]
    write_protected(output / "aggregate.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select")
    for flag in ("checkpoint-root", "updates", "output"):
        select.add_argument(f"--{flag}", required=True, type=Path)
    rehearse = commands.add_parser("rehearse")
    for flag in ("selection", "checkpoint-root", "model-dir", "template", "bundle", "packet", "output"):
        rehearse.add_argument(f"--{flag}", required=True, type=Path)
    rehearse.add_argument("--episode-id", required=True)
    rehearse.add_argument("--vllm", default="vllm")
    args = parser.parse_args()
    try:
        if args.command == "rehearse":
            print(json.dumps(rehearsal(args), indent=2, sort_keys=True))
            return 0
        rows, source_sha = read_updates(args.updates)
        selection = {**select_checkpoint(args.checkpoint_root, rows), "updates_sha256": source_sha}
        output = protected_output(args.output)
        selection_sha = write_protected(output / "selection.json", selection)
        print(json.dumps({
            "checkpoint_step": selection["selected"]["step"] if selection["selected"] else None,
            "selection_sha256": selection_sha,
            "truncation_stop_step": selection["truncation_stop_step"],
            "rejected": selection["rejected"],
        }, indent=2))
        return int(selection["selected"] is None)
    except (ImportError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Adapter verification failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    raise SystemExit(main())
