"""Modal evaluation-only screening on the reviewed #190 native caption path."""

import argparse
from dataclasses import fields
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time
from urllib.error import URLError
from urllib.request import urlopen

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.production_grpo import digest
from training.stock_grpo import CALIBRATION_EPISODES, CALIBRATION_SEED, load_pool, read_experiment, source_files
from training.v3_recipe import HALO_REVISION, STOCK_ROUTE, recipe
from training.verify_v3_adapter import write_protected

BASE = "7124f193dd2a519090f33aca8f31a20e4e8f4d8b"
WORKER = "332b104c06aa10ba96eaf4e7276637fe1f71d63f925f5228c96a4c13082eea0b"
EXPERIMENT = "9969b5a978b035278696eca2783b3d1d1fd351a231fb5b8b8ca7eb2399111a71"
INPUT = "besmella-stock-input-c101cf14607df77f4c6f26c0"
OUTPUT = "besmella-small-qwen-screen-results"
ROUTE = "small-qwen-evaluation"
VLLM = "0.32.0"
CPU = 8
GIB = 48
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
SIZES = ("0.6b", "1.7b", "4b")
CURVES = {"small": SIZES, "8b-9b": ("8b", "9b")}
CONTEXT = 8192
HYBRID = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
CANDIDATES = {
    "0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", HYBRID,
             "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"),
    "1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", HYBRID,
             "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"),
    "4b": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554",
           "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326",
           "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"),
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", HYBRID,
           "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30"),
    "9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
           "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
           "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"),
}
MODEL_MODES = {"9b": ("Qwen3_5ForConditionalGeneration", "qwen3_xml", True)}
DEFAULT_MODE = ("Qwen3ForCausalLM", "hermes", False)
ROOT = Path(__file__).resolve().parents[1]
WORKER_ENTRY = "/opt/screen/training/screen_small_qwen.py"


def check_plan(plan):
    if (plan.get("route") != ROUTE or plan.get("phase") != "evaluation-only"
            or plan.get("environment") != "main"
            or plan.get("curve", "small") not in CURVES
            or not re.fullmatch(r"bg192-qwen-curve-[0-9a-z-]+", plan.get("run_id", ""))
            or set(plan) - {"route", "phase", "environment", "run_id", "workspace", "job_minutes", "curve",
                            "funding_checked_at", "eligible_credit_usd", "other_reservations_usd",
                            "fit_allowance_usd", "validation_reserve_usd", "storage_gib_months", "egress_gib"}):
        raise ValueError("Expected a separate evaluation-only #192 plan")


def evaluation_values(halo, worker_root, frozen, model, scorer, output):
    """Resolve a02 with the same pinned stock configure path and untouched input bytes."""
    training = worker_root / "training"
    return recipe(
        halo / "examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-lora-ep1.yaml",
        model, frozen / "pool", output, frozen / "source/sources.sqlite", scorer, training / "prompt.txt",
        incremental=True, one_update=True, autoresearch=STOCK_ROUTE,
        serving_clock=training / "autoresearch-clock.json", quotation_config=training / "quotation-marks.json",
        stock_experiment=frozen / "experiment.json",
    )


def wait_for_server(process):
    for _ in range(360):
        if process.poll() is not None:
            raise RuntimeError("Candidate vLLM serving failed before health")
        try:
            with urlopen("http://127.0.0.1:8000/health", timeout=2) as res:
                if res.status == 200:
                    return
        except URLError:
            sleep(2)
    raise TimeoutError("Candidate vLLM did not reach health")


def trainer_preflight(model_path, halo, template, conf, hybrid, architecture, text_only):
    import yaml
    from accelerate import init_empty_weights
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig

    config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if config.architectures != [architecture]:
        raise ValueError("The candidate training architecture differs")
    text = config.text_config if text_only else config
    full_attention_layers = (text.layer_types.count("full_attention") if text_only else text.num_hidden_layers)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(text, trust_remote_code=False)
        model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, target_modules=list(TARGETS),
                                               task_type="CAUSAL_LM"))
    adapted = [name for name, param in model.named_parameters() if param.requires_grad and ".lora_" in name]
    if not full_attention_layers or len(adapted) != 2 * len(TARGETS) * full_attention_layers:
        raise ValueError("Attention LoRA could not attach to every full-attention layer")
    values = yaml.safe_load((halo / "examples/grpo/environmental/environmental-grpo-template.yaml").read_bytes())
    values.update({**conf, "rollout_thinking": not hybrid,
                   "model_name_or_path": str(model_path), "force_chat_template": True,
                   "text_only_model": text_only,
                   "chat_template": str(template), "num_generations": 4, "use_peft": True,
                   "lora_r": 64, "lora_alpha": 128, "lora_target_modules": list(TARGETS)})
    for config_type in (AsyncRolloutConfig, EnvironmentConfig):
        config_type(**{key.name: values[key.name] for key in fields(config_type) if key.name in values})
    return {"architecture": architecture, "training_architecture": model.get_base_model().__class__.__name__,
            "layers": text.num_hidden_layers, "full_attention_layers": full_attention_layers,
            "adapted_tensors": len(adapted), "target_modules": TARGETS, "lora_rank": 64, "lora_alpha": 128,
            "halo_revision": HALO_REVISION, "versions": {key: version(key) for key in ("torch", "peft", "transformers")},
            "candidate_config": values, "optimizer_updates": 0}


def parser_preflight(model, tokenizer, request, parser="hermes"):
    from incremental_caption import action_tools

    tools = action_tools()
    response = request(8000, {
        "model": model, "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "lookup_quran"}},
        "messages": [{"role": "user", "content": "Call lookup_quran with first_word_id 0 and last_word_id 3."}],
        "max_tokens": 128, "seed": 4, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
    })
    call, = response["choices"][0]["message"]["tool_calls"]
    function = call["function"]
    args = json.loads(function["arguments"])
    if (response["model"] != model or function["name"] != "lookup_quran"
            or set(args) != {"first_word_id", "last_word_id"} or not all(type(v) is int for v in args.values())):
        raise ValueError("The candidate server did not round-trip the native tool schema")
    return {"parser": parser, "tokenizer": tokenizer, "named_tool_response": function}


def check_native_parser(python, model, model_path, template, parser):
    probe = """
import json, sys
from pathlib import Path
from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers import ToolParserManager
model, path, template, parser = sys.argv[1:]
tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
tools = json.load(sys.stdin)
messages = [{"role": "user", "content": "Find the verse in these words."}]
call = {"name": "lookup_quran", "arguments": {"first_word_id": 0, "last_word_id": 3}}
request = ChatCompletionRequest(model=model, messages=messages, tools=tools, tool_choice="auto")
messages.extend([{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
                 {"role": "tool", "content": "verified", "tool_call_id": "call-1"}])
rendered = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                  chat_template=Path(template).read_text(), enable_thinking=False)
assert '<tool_response>' in rendered and '<tool_call>' in rendered and 'lookup_quran' in rendered
raw = "<tool_call>" + rendered.rsplit("<tool_call>", 1)[1].split("</tool_call>", 1)[0] + "</tool_call>"
parsed = ToolParserManager.get_tool_parser(parser)(tok, tools=request.tools).extract_tool_calls(raw, request)
item, = parsed.tool_calls
assert parsed.tools_called and item.function.name == call["name"]
assert json.loads(item.function.arguments) == call["arguments"]
"""
    from incremental_caption import action_tools

    subprocess.run([str(python), "-c", probe, model, str(model_path), str(template), parser],
                   input=json.dumps(action_tools()), text=True, check=True)


def prepare_shared(work, output):
    from huggingface_hub import snapshot_download
    from training.commentary_scorer import ARTIFACT_SHA256, MODEL_ID, MODEL_REVISION, verify_local_model

    started = monotonic()
    scorer = work / "nli"
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=scorer, allow_patterns=list(ARTIFACT_SHA256))
    verify_local_model(scorer)
    halo = work / "halo"
    subprocess.run(["git", "init", "-q", str(halo)], check=True)
    subprocess.run(["git", "-C", str(halo), "fetch", "-q", "--depth=1",
                    "https://github.com/whitecircle/halo.git", HALO_REVISION], check=True)
    subprocess.run(["git", "-C", str(halo), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    if subprocess.check_output(["git", "-C", str(halo), "rev-parse", "HEAD"], text=True).strip() != HALO_REVISION:
        raise ValueError("Wrong Halo revision")
    subprocess.run([sys.executable, str(ROOT / "quran_detector_setup.py"), str(work / "bin")], check=True)
    engine = work / "vllm"
    subprocess.run(["uv", "venv", "--python", sys.executable, str(engine)], check=True)
    python = engine / "bin" / "python"
    nccl = subprocess.check_output([sys.executable, str(halo / "docker/nccl_pin.py"), str(halo / "uv.lock")],
                                   text=True).strip()
    subprocess.run(["uv", "pip", "install", "--python", str(python), f"vllm=={VLLM}"], check=True)
    subprocess.run(["uv", "pip", "install", "--python", str(python), "--no-deps", f"nvidia-nccl-cu13=={nccl}"], check=True)
    patches = halo / "docker/vllm/patches"
    subprocess.run([str(python), str(patches / "patch_vllm_source.py")],
                   env={**os.environ, "PYTHONPATH": str(halo / "docker")}, check=True)
    nccl_path = subprocess.check_output([str(python), "-c",
        "from importlib.metadata import distribution; print(distribution('nvidia-nccl-cu13').locate_file('nvidia/nccl/lib/libnccl.so.2'))"], text=True).strip()
    write_protected(output / "shared-setup.json", {
        "elapsed_seconds": monotonic()-started, "halo_revision": HALO_REVISION, "vllm": VLLM,
        "nli_revision": MODEL_REVISION, "nccl_path": nccl_path,
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                       text=True).strip(),
    })


def context_tokens(tokenizer, template, messages, tools):
    return len(tokenizer.apply_chat_template(messages, tools=tools, chat_template=template, tokenize=True,
                                             return_dict=False, add_generation_prompt=True, enable_thinking=False))


def evaluate_candidate(alias, work, output, deadline):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from incremental_caption import action_tools
    from training import stock_step_zero
    from training.stock_grpo import verify_code_inputs

    started = monotonic()
    model, rev, template_pin, cfg_pin = CANDIDATES[alias]
    architecture, tool_parser, text_only = MODEL_MODES.get(alias, DEFAULT_MODE)
    frozen = Path("/frozen")
    exp = read_experiment(frozen / "experiment.json", EXPERIMENT)
    verify_code_inputs(exp, ROOT)
    source_files(frozen / "source", exp)
    sections, controls = load_pool(frozen / "pool", exp)
    source_rows = {row["id"]: row for row in sections["training"]}
    cohort = [source_rows[key] for key in CALIBRATION_EPISODES]
    seconds = sum((row["provenance"]["source_end_ms"] - row["provenance"]["source_start_ms"])
                  / 1000 for row in cohort)
    model_path, scorer = work / f"weights-{alias}", work / "nli"
    snapshot_download(model, revision=rev, local_dir=model_path,
                      allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])
    loaded = monotonic()
    template = output / "chat.jinja"
    bundled = json.loads((model_path / "tokenizer_config.json").read_bytes()).get("chat_template")
    template.write_text(bundled if bundled else (model_path / "chat_template.jinja").read_text())
    if digest(template) != template_pin or digest(model_path / "config.json") != cfg_pin:
        raise ValueError("The candidate template or model config differs from its registered revision")
    weights = {p.name: digest(p) for p in sorted(model_path.glob("*.safetensors"))}
    if not weights:
        raise ValueError("The registered model has no verified weight files")

    halo = work / "halo"
    sys.path.insert(1, str(halo))
    os.environ["PATH"] = str(work / "bin") + os.pathsep + os.environ["PATH"]
    os.environ["CAPTION_STOCK_EXPERIMENT_SHA256"] = EXPERIMENT
    values = evaluation_values(halo, ROOT, frozen, model_path, scorer, output)
    if (values["seed"], values["rollout_temperature"], values["rollout_max_tokens"],
            values["rollout_max_episode_tokens"], values["num_generations"]) != (CALIBRATION_SEED, 0.7, 1024, 4096, 4):
        raise ValueError("The resolved a02 rollout settings differ")
    template_text = template.read_text()
    trainer = trainer_preflight(model_path, halo, template, values, "enable_thinking" in template_text,
                                architecture, text_only)
    write_protected(output / "trainer-preflight.json", trainer)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tools = action_tools()
    max_prompt = max(context_tokens(tokenizer, template_text, [
        {"role": "system", "content": exp["system_prompt"]}, {"role": "user", "content": row["prompt"]}
    ], tools) for row in cohort)
    if max_prompt + values["rollout_max_episode_tokens"] > CONTEXT:
        raise ValueError("The complete a02 passage and generation budget cannot fit the candidate context")
    engine = work / "vllm"
    python = engine / "bin" / "python"
    patches = halo / "docker/vllm/patches"
    shared = json.loads((output.parent / "shared-setup.json").read_bytes())
    check_native_parser(python, model, model_path, template, tool_parser)
    warm_begin = monotonic()
    model_flags = ["--language-model-only"] if text_only else []
    server = subprocess.Popen([str(engine / "bin/vllm"), "serve", str(model_path), "--served-model-name", model,
        "--host", "127.0.0.1", "--port", "8000", "--tensor-parallel-size", "1", "--max-model-len", str(CONTEXT),
        "--max-num-batched-tokens", str(CONTEXT), "--max-num-seqs", "32", "--gpu-memory-utilization", "0.65",
        "--enforce-eager", "--dtype", "bfloat16", "--generation-config", "vllm", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", tool_parser, "--reasoning-parser", "qwen3",
        "--chat-template", str(template), "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--weight-transfer-config", '{"backend":"nccl"}', *model_flags],
        env={**os.environ, "PYTHONPATH": str(patches), "VLLM_NCCL_SO_PATH": shared["nccl_path"], "VLLM_SERVER_DEV_MODE": "1",
             "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"})
    try:
        wait_for_server(server)
        ready = monotonic()
        parser = parser_preflight(model, template_pin, stock_step_zero.request, tool_parser)
        parser["auto_parser_and_tool_response_roundtrip"] = "passed"
        write_protected(output / "tool-preflight.json", parser)
        metrics = []
        native_request = stock_step_zero.request

        def measured_request(port, body):
            if time() >= deadline - 5:
                raise TimeoutError("Insufficient reserved time for another native request")
            start = monotonic()
            response = native_request(port, body)
            metrics.append({"start": start - ready, "seconds": monotonic() - start, **response["usage"],
                            "tool_calls": len(response["choices"][0]["message"].get("tool_calls") or [])})
            return response

        stock_step_zero.request = measured_request
        pins = {"route": ROUTE, "screening_only": True, "stock_evaluator_commit": BASE, "stock_worker_sha256": WORKER,
                "frozen_experiment_sha256": EXPERIMENT, "pool_sha256": exp["pool_sha256"],
                "source_sha256": exp["source_index_sha256"], "model": model, "model_revision": rev,
                "tokenizer_sha256": digest(model_path / "tokenizer.json"), "chat_template_sha256": template_pin,
                "candidate_config_sha256": cfg_pin, "screening_code_sha256": digest(Path(__file__)),
                "precision": "bfloat16", "gpu": "H200:1", "vllm": VLLM, "parser": tool_parser,
                "text_only_model": text_only,
                "seed": CALIBRATION_SEED, "episodes": CALIBRATION_EPISODES, "draws": 4,
                "temperature": values["rollout_temperature"], "per_turn_tokens": values["rollout_max_tokens"],
                "per_episode_tokens": values["rollout_max_episode_tokens"], "context": CONTEXT}
        base = {"repo": model, "revision": rev, "weights": weights}
        start = monotonic()
        stock_step_zero.evaluate(values, exp, pins, sections["training"], controls, output, model, base)
        final = monotonic()
        (output / "step-zero.json").rename(output / "screening.json")
        write_protected(output / "timing.json", {
            "model_load_seconds": loaded-started, "cold_candidate_seconds": ready-started,
            "cold_server_seconds": ready-warm_begin,
            "evaluation_seconds": final-start, "warm_screen_seconds": final-ready-metrics[0]["start"] if metrics else None,
            "source_seconds_once": seconds, "source_seconds_four_draws": 4*seconds, "requests": metrics,
            "gpu": shared["gpu"], "max_frozen_transcript_prompt_tokens": max_prompt,
        })
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def invoke_candidate(alias, work, output, deadline):
    """Run each server in its own process group so a failed size releases the GPU."""
    with (output / "worker.log").open("x") as log:
        child = subprocess.Popen([sys.executable, WORKER_ENTRY, "candidate", alias, str(work),
                                  str(output), str(deadline)], stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            return child.wait(timeout=max(0, deadline-time())), False
        except subprocess.TimeoutExpired:
            return 124, True
        finally:
            # The vLLM engine has children of its own. Drain the entire group,
            # including any subprocess lingering after the candidate exits.
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def run_sizes(work, output, deadline, invoke=invoke_candidate, *, sizes=SIZES):
    """Keep every completed candidate, even after an earlier scoring or infrastructure failure."""
    summaries = {}
    for position, alias in enumerate(sizes):
        directory = output / alias
        directory.mkdir()
        began = time()
        # Retain a fair slice for each size, redistributing unused time.
        remaining = len(sizes)-position
        cleanup_reserve = 15*remaining
        allotted = max(0, (deadline-began-cleanup_reserve)/remaining)
        try:
            code, timed_out = invoke(alias, work, directory, began+allotted)
        except OSError as error:
            print(f"{alias} could not start: {error}", flush=True)
            code, timed_out = 1, False
        receipt = directory / "screening.json"
        timing = directory / "timing.json"
        complete = code == 0 and receipt.is_file() and timing.is_file()
        summary = {"model": CANDIDATES[alias][0], "revision": CANDIDATES[alias][1],
                   "status": "completed" if complete else "infrastructure-failure",
                   "exit_code": code, "timeout": timed_out, "allotted_seconds": allotted,
                   "elapsed_seconds": time()-began, "optimizer_updates": 0}
        if complete:
            summary.update(receipt_sha256=digest(receipt), timing_sha256=digest(timing))
        write_protected(directory / "terminal.json", summary)
        summaries[alias] = summary
        print(alias, summary["status"], flush=True)
    return summaries


def run_curve(work, output, deadline, sizes):
    if digest(Path("/opt/stock.tgz")) != WORKER:
        raise ValueError("The sealed evaluator archive changed inside the worker")
    started = monotonic()
    prepare_shared(work, output)
    results = run_sizes(work, output, deadline, sizes=sizes)
    write_protected(output / "curve.json", {"route": ROUTE, "order": sizes, "models": results,
                    "elapsed_seconds": monotonic()-started, "optimizer_updates": 0})
    return 0 if all(row["status"] == "completed" for row in results.values()) else 1


def modal_worker(plan, volume, deadline):
    from training.verify_v3_adapter import write_protected

    os.umask(0o077)
    output = Path("/screen-results") / plan["run_id"]
    output.mkdir()
    write_protected(output / "plan.json", plan)
    volume.commit()
    code = 1
    try:
        deadline = min(deadline, time()+60*plan["job_minutes"]-20)
        with TemporaryDirectory() as tmp, (output / "worker.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, WORKER_ENTRY, "worker", str(output), tmp, str(deadline),
                                     plan.get("curve", "small")],
                                    stdout=log, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    volume.commit()
            code = proc.returncode
        return code
    finally:
        write_protected(output / "terminal.json", {"run_id": plan["run_id"], "exit_code": code})
        volume.commit()


def main():
    if sys.argv[1:2] == ["worker"]:
        output, work, deadline, curve = sys.argv[2:]
        raise SystemExit(run_curve(Path(work), Path(output), float(deadline), CURVES[curve]))
    if sys.argv[1:2] == ["candidate"]:
        alias, work, output, deadline = sys.argv[2:]
        evaluate_candidate(alias, Path(work), Path(output), float(deadline))
        return
    from training.launch_modal import IMAGE
    from training.launch_modal_stock import package
    from training.modal_halo import STARTUP_SECONDS, check_workspace, credit_plan, dispatch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "submit"))
    cli.add_argument("plan", type=Path)
    args = cli.parse_args()
    plan = json.loads(args.plan.read_bytes())
    check_plan(plan)
    cost = credit_plan(plan, 1, cpu=CPU, memory_gib=GIB, require_validation=False)
    sizes = CURVES[plan.get("curve", "small")]
    print(json.dumps({"run_id": plan["run_id"], "candidates": {alias: CANDIDATES[alias] for alias in sizes}, "cost": cost}),
          flush=True)
    with TemporaryDirectory() as folder:
        bundle = Path(folder) / "worker.tgz"
        if package(bundle) != WORKER:
            raise ValueError("The stock evaluator archive differs from reviewed #190")
        if args.action == "preflight":
            return
        import modal

        check_workspace()
        options = {"environment_name": "main", "version": 2}
        inputs = modal.Volume.from_name(INPUT, **options)
        results = modal.Volume.from_name(OUTPUT, create_if_missing=True, **options)
        app = modal.App(plan["run_id"])
        image = (modal.Image.from_registry(IMAGE).entrypoint([])
                 .run_commands("python -m pip install --no-cache-dir modal==1.7.0")
                 .add_local_file(bundle, "/opt/stock.tgz", copy=True)
                 .add_local_file(Path(__file__), WORKER_ENTRY, copy=True)
                 .run_commands("tar -xzf /opt/stock.tgz -C /opt/screen")
                 .env({"PYTHONPATH": "/opt/screen"}))
        job = app.function(image=image, gpu="H200", cpu=CPU, memory=GIB * 1024,
                           timeout=plan["job_minutes"] * 60, scaledown_window=2, serialized=True,
                           startup_timeout=STARTUP_SECONDS, max_containers=1, retries=0,
                           volumes={"/frozen": inputs.with_mount_options(read_only=True), "/screen-results": results},
                           include_source=False)(modal_worker)
        code = dispatch(modal, plan, cost, app, job, (plan, results), terminal_volume=results)
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
