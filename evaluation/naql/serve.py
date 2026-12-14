"""Serve the pinned Naql base and adapter inside the Halo vLLM companion."""
import argparse
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile

BASE = "Qwen/Qwen3.5-9B"
BASE_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ADAPTER = "younos/Naql-9B-Halo-Reproduction"
ADAPTER_REV = "f640fa3b408d45850ebbfa49a21e9aa89f391e8f"
TEMPLATE_SHA = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
WEIGHTS_SHA = "be6c972f7d60eb62bf768d6b0da0074c1cca7e1c83400f7a700fc3d0c67bbc4e"
VLLM_VERSION = "0.32.0"


def model_files(work):
    from huggingface_hub import snapshot_download
    from runtime.serving.qwen_adapter import prepare
    base = Path(snapshot_download(BASE, revision=BASE_REV, token=False,
                     allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"]))
    checkpoint = Path(snapshot_download(ADAPTER, revision=ADAPTER_REV, token=False,
                          allow_patterns=["adapter_config.json", "adapter_model.safetensors"]))
    with (checkpoint / "adapter_model.safetensors").open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA:
            raise ValueError("Unexpected checkpoint 30 weights")
    template = json.loads((base / "tokenizer_config.json").read_bytes()).get("chat_template")
    template = template or (base / "chat_template.jinja").read_text(encoding="utf-8")
    if sha256(template.encode()).hexdigest() != TEMPLATE_SHA:
        raise ValueError("Qwen template changed")
    chat = work / "chat.jinja"
    chat.write_text(template, encoding="utf-8")
    return base, prepare(checkpoint, work / "adapter"), chat


def command(binary, base, adapter, chat, host, port):
    return [binary, "serve", str(base), "--host", host, "--port", str(port),
            "--served-model-name", "caption-stock", "--tensor-parallel-size", "1",
            "--dtype", "bfloat16", "--language-model-only", "--enforce-eager",
            "--max-model-len", "16384", "--max-num-batched-tokens", "16384", "--max-num-seqs", "48",
            "--gpu-memory-utilization", "0.85", "--generation-config", "vllm", "--enable-prefix-caching",
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
            "--chat-template", str(chat), "--enable-lora", "--max-lora-rank", "64", "--max-cpu-loras", "1",
            "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
            "--lora-modules", "caption-adapter=" + str(adapter)]


def stop_process(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host", default="127.0.0.1")
    cli.add_argument("--port", type=int, default=8000)
    args = cli.parse_args(argv)
    if not 1 <= args.port <= 65535:
        cli.error("--port must be between 1 and 65535")
    try:
        binary = shutil.which("vllm")
        if not binary or version("vllm") != VLLM_VERSION:
            raise RuntimeError(f"Expected preinstalled vLLM {VLLM_VERSION} in the Halo companion image.")

        os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
        # The archived run used Model Runner V1 and the upstream strict-tool default.
        env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="0", VLLM_NO_USAGE_STATS="1")
        env.pop("VLLM_SERVER_DEV_MODE", None)
        env.pop("VLLM_ENFORCE_STRICT_TOOL_CALLING", None)

        def exit_on_signal(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, exit_on_signal)
        signal.signal(signal.SIGINT, exit_on_signal)
        with tempfile.TemporaryDirectory(prefix="naql-vllm-") as tmp:
            files = model_files(Path(tmp))
            proc = subprocess.Popen(command(binary, *files, args.host, args.port), env=env, start_new_session=True)
            try:
                status = proc.wait()
                return status if status >= 0 else 128 - status
            finally:
                stop_process(proc)
    except PackageNotFoundError:
        cli.exit(1, f"Server failed: expected preinstalled vLLM {VLLM_VERSION} in the Halo companion image.\n")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"Server failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
