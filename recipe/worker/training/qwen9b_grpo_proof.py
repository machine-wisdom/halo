"""Demonstrate one real Halo GRPO update and fresh serving reload on Qwen3.5-9B."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from shlex import quote
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time
from urllib.request import ProxyHandler, Request, build_opener

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.production_grpo import digest, sampled_passages, summarize_groups
from training.screen_small_qwen import (
    BASE, CANDIDATES, CONTEXT, EXPERIMENT, INPUT, OUTPUT, ROOT, TARGETS, WORKER,
    check_native_parser, evaluation_values, parser_preflight, prepare_shared, wait_for_server,
)
from training.stock_grpo import CALIBRATION_EPISODES, load_pool, read_experiment, scripted_controls_pass, source_files, verify_code_inputs
from training.verify_v3_adapter import ADAPTER_ALIAS, STOCK_ALIAS, fresh_engine, write_protected

MODEL, REVISION, TEMPLATE, CONFIG = CANDIDATES["9b"]
ROUTE = "qwen9b-one-update-proof"
SCREEN_RUN = "bg192-qwen-curve-8b9b-a01"
RESULT = "besmella-qwen9b-route-proof"
STEP_KEY = "optimizer-authorized:196"
CPU = 16
GIB = 96
ENTRY = "/opt/proof/training/qwen9b_grpo_proof.py"


def check_plan(plan):
    phase = plan.get("phase")
    if (plan.get("route") != ROUTE or phase not in ("one-update", "reload-only") or plan.get("environment") != "main"
            or not re.fullmatch(r"bg196-qwen9b-proof-[0-9a-z-]+", plan.get("run_id", ""))
            or not re.fullmatch(r"[0-9a-f]{64}", plan.get("screen_sha256", ""))
            or set(plan) - {"route", "phase", "environment", "run_id", "workspace", "job_minutes", "screen_sha256",
                            "funding_checked_at", "eligible_credit_usd", "other_reservations_usd", "fit_allowance_usd",
                            "validation_reserve_usd", "storage_gib_months", "egress_gib", "source_run", "source_step_sha256"}):
        raise ValueError("Use a fixed #196 proof or reload-only plan")
    if phase == "reload-only":
        if (not re.fullmatch(r"bg196-qwen9b-proof-[0-9a-z-]+", plan.get("source_run", ""))
                or plan["source_run"] == plan["run_id"]
                or not re.fullmatch(r"[0-9a-f]{64}", plan.get("source_step_sha256", ""))):
            raise ValueError("A reload must cite the prior proof run and completed-step receipt")
    elif {"source_run", "source_step_sha256"} & plan.keys():
        raise ValueError("A new proof does not resume or repeat an optimizer step")


def check_screen(raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError("The 9B screen digest differs")
    receipt = json.loads(raw)
    pins = receipt["pins"]
    traces = {f"rollout-{i:02d}-{draw:02d}.json" for i in range(8) for draw in range(4)}
    groups = receipt["reports"]["stochastic"]
    if (receipt["optimizer_updates"] != 0 or not pins["screening_only"] or pins["model"] != MODEL
            or pins["model_revision"] != REVISION or pins["stock_evaluator_commit"] != BASE
            or pins["frozen_experiment_sha256"] != EXPERIMENT or pins["stock_worker_sha256"] != WORKER
            or tuple(pins["episodes"]) != CALIBRATION_EPISODES or pins["draws"] != 4
            or set(receipt["rollout_trace_sha256"]) != traces or not scripted_controls_pass(receipt["reports"]["controls"])
            or tuple(row["episode_id"] for row in groups) != CALIBRATION_EPISODES):
        raise ValueError("The matching 32-draw 9B screen or its scripted controls did not verify")
    if not screen_reward_separates(groups):
        raise ValueError("The live 9B screen has no within-passage scalar reward separation")
    return receipt


def screen_reward_separates(groups):
    return all(type(row.get("tied")) is bool and row.get("samples") == 4 for row in groups) and any(
        not row["tied"] for row in groups)


def proof_values(halo, frozen, model, scorer, output, template, dataset):
    values = evaluation_values(halo, ROOT, frozen, model, scorer, output)
    values.update(dataset=[str(dataset)], max_steps=1, num_generations=4, gradient_accumulation_steps=32,
                  steps_per_generation=32, per_device_train_batch_size=1, learning_rate=3e-5,
                  model_name=MODEL, force_chat_template=True, chat_template=str(template), text_only_model=False,
                  save_strategy="no", logging_steps=1,
                  bf16=True, fp16=False,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, request_timeout=75,
                  episode_timeout=300, sync_weights_every_n_steps=1)
    return values


def fixed_probes(cohort, experiment, tokenizer, template):
    from incremental_caption import action_tools

    continuations = {
        "lookup": "<tool_call>\n<function=lookup_quran>\n<parameter=first_word_id>\n0\n</parameter>\n"
                  "<parameter=last_word_id>\n3\n</parameter>\n</function>\n</tool_call>",
        "caption": "<tool_call>\n<function=emit_commentary>\n<parameter=first_word_id>\n0\n</parameter>\n"
                   "<parameter=last_word_id>\n3\n</parameter>\n<parameter=text>\nThe speaker continues his address.\n"
                   "</parameter>\n</function>\n</tool_call>",
    }
    suffixes = {kind: tokenizer.encode(text, add_special_tokens=False) for kind, text in continuations.items()}
    probes = []
    for row in cohort:
        messages = [{"role": "system", "content": experiment["system_prompt"]},
                    {"role": "user", "content": row["prompt"]}]
        prefix = tokenizer.apply_chat_template(messages, tools=action_tools(), chat_template=template,
                                                tokenize=True, return_dict=False, add_generation_prompt=True,
                                                enable_thinking=False)
        for kind, suffix in suffixes.items():
            if len(suffix) < 16 or len(prefix) + len(suffix) + 1 > CONTEXT:
                raise ValueError("The fixed multi-token probe falls outside the registered context")
            probes.append({"episode_id": row["id"], "kind": kind, "first_scored_token": len(prefix),
                           "token_ids": prefix + suffix})
    return probes


def probe_scores(reply, alias, fixed):
    if reply["model"] != alias:
        raise ValueError("The serving probe identified a different policy")
    choice, = reply["choices"]
    token_ids = fixed["token_ids"]
    scores = choice["prompt_logprobs"]
    if choice["prompt_token_ids"] != token_ids or len(scores) != len(token_ids):
        raise ValueError("The engine did not score the exact fixed tokens")
    selected = {}
    for position in range(fixed["first_scored_token"], len(token_ids)):
        token = token_ids[position]
        value = scores[position][str(token)]["logprob"]
        if not math.isfinite(value):
            raise ValueError("The fixed token score is not finite")
        selected[f"position:{position}:token:{token}"] = value
    return selected


def measured_probe(port, alias, probes):
    from passage_run import RejectRedirects

    opener = build_opener(ProxyHandler({}), RejectRedirects())
    observations = []
    for fixed in probes:
        payload = json.dumps({"model": alias, "prompt": fixed["token_ids"], "temperature": 0, "seed": 20261208,
                              "max_tokens": 1, "prompt_logprobs": 1, "return_token_ids": True}).encode()
        replies = []
        for _ in range(3):
            request = Request(f"http://127.0.0.1:{port}/v1/completions", data=payload,
                              headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=45) as response:
                replies.append(probe_scores(json.load(response), alias, fixed))
        observations.append({"episode_id": fixed["episode_id"], "kind": fixed["kind"], "replicates": replies})
    return observations


def compare_reload(stock, updated, fresh, adapter):
    groups = []
    for arms in zip(stock, updated, fresh, adapter, strict=True):
        (episode, kind), = {(arm["episode_id"], arm.get("kind")) for arm in arms}
        batches = [arm["replicates"] for arm in arms]
        if any(len(batch) != 3 for batch in batches):
            raise ValueError("Expected three repeatability probes for every serving arm")
        common = set.intersection(*(set(item) for batch in batches for item in batch))
        tokens = []
        live_vector, reload_vector = [], []
        for key in sorted(common):
            spread = max(max(item[key] for item in batch) - min(item[key] for item in batch) for batch in batches)
            center = [sum(item[key] for item in batch) / len(batch) for batch in batches]
            live_delta, loaded_delta = center[1] - center[0], center[3] - center[2]
            floor = max(3 * spread, 1e-5)
            live_vector.append(live_delta if abs(live_delta) > floor else 0)
            reload_vector.append(loaded_delta if abs(loaded_delta) > floor else 0)
            tokens.append({"token": key, "live_delta": live_delta, "reload_delta": loaded_delta,
                           "repeatability_range": spread, "baseline_engine_delta": center[2] - center[0]})
        stock_distance = math.hypot(*live_vector)
        adapter_distance = math.dist(live_vector, reload_vector)
        groups.append({"episode_id": episode, "kind": kind, "tokens": tokens, "common_token_count": len(common),
                       "stock_distance_from_live": stock_distance, "reload_distance_from_live": adapter_distance,
                       "informative": stock_distance > 0 or any(reload_vector),
                       "closer_to_live": adapter_distance < stock_distance})
    informative = sum(group["informative"] for group in groups)
    closer = sum(group["closer_to_live"] for group in groups)
    return {"passed": informative >= 2 and 2 * closer > informative, "probes": len(groups),
            "informative_probes": informative, "closer_to_live_probes": closer, "comparisons": groups}


def factor_state(model):
    """Observe the full Qwen3.5 namespace and its actual trainable parameters."""
    base = model.get_base_model()
    configuration = base.config.text_config
    expected_layers = {i for i, kind in enumerate(configuration.layer_types) if kind == "full_attention"}
    if len(expected_layers) != 8 or len(configuration.layer_types) != 32:
        raise ValueError("The pinned Qwen3.5 training architecture differs")
    observed = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        match = re.fullmatch(r"base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])\.[^.]+\.weight", name)
        if not match or int(match[1]) not in expected_layers or match[2] not in TARGETS:
            raise ValueError(f"Unexpected trainable tensor {name}")
        module = base.get_submodule(f"model.language_model.layers.{match[1]}.self_attn")
        observed[name] = (parameter, {"layer_index": int(match[1]), "layer_type": "full_attention",
                                     "attention_class": type(module).__name__, "projection": match[2], "factor": match[3]})
    if {(row[1]["layer_index"], row[1]["projection"], row[1]["factor"]) for row in observed.values()} != {
            (layer, projection, factor) for layer in expected_layers for projection in TARGETS for factor in ("A", "B")}:
        raise ValueError("The real trainer has incomplete full-attention adapters")
    return observed


def local_tensor(tensor):
    return tensor.to_local().detach() if hasattr(tensor, "to_local") else tensor.detach()


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def snapshot_adapter(model, output, factors):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    target = output / "update-state"
    tensors = {name: local_tensor(parameter).cpu().clone() for name, (parameter, _) in factors.items()}
    state = get_peft_model_state_dict(model, state_dict=tensors, adapter_name="default", save_embedding_layers=False)
    if len(state) != len(tensors):
        raise ValueError("The persisted adapter does not contain all actual trainable factors")
    pending = target / "weights.pending.safetensors"
    save_file(state, pending, metadata={"format": "pt"})
    pending.rename(target / "adapter_model.safetensors")
    return {name: digest(target / name) for name in ADAPTER_FILES}


def materialize_adapter(snapshot, step, destination):
    weights = {name: digest(snapshot / name) for name in ADAPTER_FILES}
    if step.get("model_revision") != REVISION or step.get("adapter_files") != weights:
        raise ValueError("The preserved learned adapter bytes differ")
    temporary = destination.with_name(destination.name + ".pending")
    temporary.mkdir()
    for name in ADAPTER_FILES:
        shutil.copyfile(snapshot / name, temporary / name)
    write_protected(temporary / "receipt.json", {"step": 1, "files": weights})
    temporary.rename(destination)
    return destination


def eager_serving_entry(vllm, work):
    """Keep the frozen serving loader and disable graph capture for a recovery probe."""
    wrapper = work / "vllm-eager"
    wrapper.write_text(f'#!/bin/sh\nexec {quote(str(vllm))} "$@" --enforce-eager\n')
    wrapper.chmod(0o700)
    return wrapper


class MeasurementComplete(Exception):
    """Stop a recovery trainer immediately after its first folded push."""


class ProofRolloutStartup:
    def _start_rollout_generation(self):
        result = super()._start_rollout_generation()
        step = 0 if self.proof_restore is None else 1
        if not (self.proof_output / f"live-{step}.json").is_file():
            raise ValueError("Halo did not produce the starting folded-policy probe")
        if self.proof_restore is not None:
            raise MeasurementComplete()
        return result


def train(output, config, restore=None):
    import torch
    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo import environmental
    from transformers import TrainerCallback

    from training import incremental_environment  # noqa: F401, register the frozen native environment.
    from training.streaming_update import record_native_batch

    probes = json.loads((output / "fixed-probes.json").read_bytes())
    class RouteReceipt(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer
            self.completed = False

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if restore is not None:
                return
            self.factors = factor_state(model)
            if any(torch.count_nonzero(local_tensor(p)).item() for p, row in self.factors.values() if row["factor"] == "B"):
                raise ValueError("The proof requires zero initial adapter deltas")
            snapshot = output / "update-state"
            snapshot.mkdir()
            model.peft_config["default"].save_pretrained(snapshot)

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if restore is not None:
                raise ValueError("A reload-only worker cannot enter the optimizer")
            groups = self.trainer.groups
            if (state.global_step != 0 or (output / "optimizer-ready.json").exists()
                    or tuple(sorted(group["passage"][0] for group in groups)) != tuple(sorted(CALIBRATION_EPISODES))
                    or not any(not group["degenerate"] for group in groups)):
                raise ValueError("Require eight distinct training groups with observed reward separation before the one update")
            gradients = {name: float(local_tensor(parameter.grad).float().norm())
                         for name, (parameter, _) in self.factors.items() if parameter.grad is not None}
            if not gradients or not all(map(math.isfinite, gradients.values())) or max(gradients.values()) <= 0:
                raise ValueError("The actual Halo batch has no finite nonzero adapter gradient")
            self.before = {name: local_tensor(parameter).cpu().clone() for name, (parameter, _) in self.factors.items()}
            pending = output / "optimizer-ready.pending.json"
            write_protected(pending, {"updates_before": 0, "groups": groups, "grad_norms": gradients})
            pending.rename(output / "optimizer-ready.json")
            limit = monotonic() + 90
            while not (output / "optimizer-permit.json").is_file():
                if monotonic() >= limit:
                    raise TimeoutError("The cloud supervisor did not commit the one-update permission")
                sleep(1)

        def on_optimizer_step(self, args, state, control, model=None, **kwargs):
            changed = defaultdict(list)
            for name, (parameter, row) in self.factors.items():
                current = local_tensor(parameter).cpu()
                if not torch.equal(self.before[name], current):
                    delta = float((current.float() - self.before[name].float()).norm())
                    changed[row["layer_index"]].append({**row, "name": name, "delta_l2": delta})
            self.completed = bool(changed) and not self.trainer.accelerator.optimizer_step_was_skipped
            files = snapshot_adapter(model, output, self.factors) if self.completed else {}
            write_protected(output / "optimizer-step.json", {"optimizer_updates": int(self.completed),
                            "model_revision": REVISION, "adapter_files": files,
                            "changed_full_attention_layers": len(changed), "changed_linear_attention_layers": 0,
                            "changed_tensors_by_layer": dict(changed)})
            if not self.completed:
                raise ValueError("The optimizer did not change the real adapter tensors")

        def on_step_end(self, args, state, control, **kwargs):
            if not self.completed or state.global_step != 1:
                raise ValueError("Expected exactly the step-one changed adapter")
            self.trainer._sync_weights_to_engine_fenced(force=True)

    class OneUpdateTrainer(ProofRolloutStartup, environmental.DistributedAsyncEnvironmentalGRPOTrainer):
        def __init__(self, *args, **kwargs):
            self.proof_output = output
            self.proof_restore = restore
            super().__init__(*args, **kwargs)
            if restore is not None:
                from halo.checkpoint.parallel.adapters import restore_adapters

                if not restore_adapters(restore, self.model, is_cp_mode=False):
                    raise ValueError("The preserved step-one state did not restore for folded measurement")
            self.groups = []
            self.batches = 0
            self.add_callback(RouteReceipt(self))

        def _collect_and_score_rollouts(self, inputs):
            self.sampled_proof_inputs = sampled_passages(inputs)
            return super()._collect_and_score_rollouts(inputs)

        def _populate_completion_logs(self, rollout_results, rewards, advantages, mode):
            if mode == "train":
                self.batches += 1
                self.groups.extend(summarize_groups([(identity, result.counts_toward_baseline, result.total_reward)
                                   for identity, result in zip(self.sampled_proof_inputs, rollout_results, strict=True)], 4))
                record_native_batch(output, 0, rollout_results, rewards, advantages, self.batches)
            return super()._populate_completion_logs(rollout_results, rewards, advantages, mode)

        def _sync_weights_to_engine_fenced(self, force=False):
            synced = super()._sync_weights_to_engine_fenced(force)
            probe_step = 1 if restore is not None else self.state.global_step
            path = output / f"live-{probe_step}.json"
            if synced and self.state.global_step in (0, 1) and not path.exists():
                write_protected(path, measured_probe(8000, MODEL, probes))
            return synced

    environmental.log_script_dataset_examples = lambda *args, **kwargs: None
    environmental.DistributedAsyncEnvironmentalGRPOTrainer = OneUpdateTrainer
    sys.argv = [sys.argv[0], str(config)]
    try:
        with_distributed_teardown(environmental.main)()
    except MeasurementComplete:
        if restore is None:
            raise


def stop_process(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def supervise_trainer(child, output, results, guard, run_id, deadline):
    committed_at = time()
    ready, permit = output / "optimizer-ready.json", output / "optimizer-permit.json"
    while time() < deadline:
        try:
            return child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            if ready.is_file() and not permit.exists():
                if guard is None:
                    raise ValueError("A reload-only worker cannot grant an optimizer permit")
                claim = {"run_id": run_id, "pending_update_receipt_sha256": digest(ready)}
                if not guard.put(STEP_KEY, claim, skip_if_exists=True):
                    raise ValueError("The #196 proof already authorized its only optimizer step")
                results.commit()
                write_protected(permit, claim)
            if time() - committed_at >= 20:
                results.commit()
                committed_at = time()
    raise TimeoutError("The one-update proof exceeded its trainer reservation")


def run_worker(plan, results, guard, output, work, deadline, recovery=None):
    import yaml
    from datasets import Dataset, DatasetDict
    from huggingface_hub import snapshot_download
    from passage_run import request
    from transformers import AutoTokenizer
    from training.stock_runtime import meaning_episode

    frozen = Path("/frozen")
    experiment = read_experiment(frozen / "experiment.json", EXPERIMENT)
    verify_code_inputs(experiment, ROOT)
    source_files(frozen / "source", experiment)
    sections, _ = load_pool(frozen / "pool", experiment)
    eligible = {row["id"]: row for row in sections["training"]}
    cohort = [eligible[key] for key in CALIBRATION_EPISODES]
    dataset = work / "dataset"
    DatasetDict({"train": Dataset.from_list([{"prompt": row["prompt"], "record": json.dumps(meaning_episode(row))}
                                            for row in cohort])}).save_to_disk(str(dataset))
    prepare_shared(work, output)
    halo, model = work / "halo", work / "model"
    shim = work / "nccl_compat"
    transport = shim / "halo/weight_sync/transport"
    transport.mkdir(parents=True)
    for name in ("halo", "halo/weight_sync"):
        (shim / name / "__init__.py").touch()
    (transport / "nccl_library.py").write_text("from vllm.distributed.device_communicators.pynccl_wrapper import *\n")
    snapshot_download(MODEL, revision=REVISION, local_dir=model, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])
    template = output / "chat.jinja"
    bundled = json.loads((model / "tokenizer_config.json").read_bytes()).get("chat_template")
    template.write_text(bundled if bundled else (model / "chat_template.jinja").read_text())
    if digest(template) != TEMPLATE or digest(model / "config.json") != CONFIG:
        raise ValueError("The 9B tokenizer template or composite model differs")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    probes = fixed_probes(cohort, experiment, tokenizer, template.read_text())
    probe_path = output / "fixed-probes.json"
    write_protected(probe_path, probes)
    if recovery is not None and digest(probe_path) != digest(recovery / probe_path.name):
        raise ValueError("The recovery probe token sequences differ from the original run")
    weights = {item.name: digest(item) for item in sorted(model.glob("*.safetensors"))}
    if not weights:
        raise ValueError("The pinned model has no weights")
    write_protected(output / "model-weights.json", {"model_revision": REVISION, "sha256_by_file": weights})
    os.environ["CAPTION_STOCK_EXPERIMENT_SHA256"] = EXPERIMENT
    values = proof_values(halo, frozen, model, work / "nli", work / "trainer", template, dataset)
    config = output / "frozen-config.yaml"
    config.write_text(yaml.safe_dump(values))
    python = work / "vllm/bin/python"
    vllm = work / "vllm/bin/vllm"
    check_native_parser(python, MODEL, model, template, "qwen3_xml")
    shared = json.loads((output / "shared-setup.json").read_bytes())
    serving_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "PYTHONPATH": f"{halo / 'docker/vllm/patches'}:{shim}",
                   "VLLM_NCCL_SO_PATH": shared["nccl_path"], "VLLM_SERVER_DEV_MODE": "1",
                   "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
    training_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "RAY_TMPDIR": str(work),
                    "PYTHONPATH": f"{halo}:{ROOT}", "PATH": str(work / "bin") + os.pathsep + os.environ["PATH"]}
    server = [str(vllm), "serve", str(model), "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", "8000",
              "--tensor-parallel-size", "1", "--max-model-len", str(CONTEXT), "--max-num-batched-tokens", str(CONTEXT),
              "--max-num-seqs", "8", "--gpu-memory-utilization", "0.85", "--enforce-eager", "--dtype", "bfloat16",
              "--generation-config", "vllm", "--enable-prefix-caching", "--enable-auto-tool-choice",
              "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3", "--chat-template", str(template),
              "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
              "--weight-transfer-config", '{"backend":"nccl"}']
    if recovery is not None:
        original_step = json.loads((recovery / "optimizer-step.json").read_bytes())
        checkpoint = materialize_adapter(recovery / "update-state", original_step, output / "checkpoint-1")
        shutil.copyfile(recovery / "live-0.json", output / "live-0.json")
        if (recovery / "live-1.json").is_file():
            shutil.copyfile(recovery / "live-1.json", output / "live-1.json")
    needs_folded = not (output / "live-1.json").is_file()
    if needs_folded:
        trainer_extra = [str(checkpoint)] if recovery is not None else []
        engine = trainer = None
        try:
            with (output / "vllm.log").open("xb") as log:
                engine = subprocess.Popen(server, stdout=log, stderr=subprocess.STDOUT, env=serving_env)
            wait_for_server(engine)
            write_protected(output / "tool-preflight.json", parser_preflight(MODEL, TEMPLATE, request, "qwen3_xml"))
            subprocess.run(["ray", "start", "--head", "--node-ip-address=127.0.0.1", "--port=6379", "--num-cpus=12",
                            "--num-gpus=0", "--include-dashboard=false", "--disable-usage-stats"], env=training_env, check=True)
            try:
                with (output / "trainer.log").open("xb") as log:
                    trainer = subprocess.Popen(["torchrun", "--standalone", "--nproc_per_node=1", ENTRY, "trainer",
                                                str(output), str(config), *trainer_extra], cwd=halo, env=training_env,
                                               stdout=log, stderr=subprocess.STDOUT)
                code = supervise_trainer(trainer, output, results, guard, plan["run_id"], deadline - 900)
                if code:
                    raise RuntimeError(f"The Halo trainer exited with code {code}")
            finally:
                stop_process(trainer)
                subprocess.run(["ray", "stop", "--force"], env=training_env, check=False)
        finally:
            stop_process(engine)
            results.commit()

    if recovery is None:
        original_step = json.loads((output / "optimizer-step.json").read_bytes())
        checkpoint = materialize_adapter(output / "update-state", original_step, output / "checkpoint-1")
    results.commit()

    probes = json.loads((output / "fixed-probes.json").read_bytes())
    stock, updated = (json.loads((output / f"live-{step}.json").read_bytes()) for step in (0, 1))
    reload_output = output / "fresh-reload"
    reload_output.mkdir()
    os.environ.update(CUDA_VISIBLE_DEVICES="1" if needs_folded else "0", PYTHONPATH=str(halo / "docker/vllm/patches"))
    serving = eager_serving_entry(vllm, work) if recovery is not None else vllm
    with fresh_engine(str(serving), model, checkpoint, template, reload_output, matched_logits=True) as port:
        fresh_stock = measured_probe(port, STOCK_ALIAS, probes)
        fresh_adapter = measured_probe(port, ADAPTER_ALIAS, probes)
    write_protected(reload_output / "stock.json", fresh_stock)
    write_protected(reload_output / "adapter.json", fresh_adapter)
    receipt = compare_reload(stock, updated, fresh_stock, fresh_adapter)
    receipt.update(adapter_sha256=digest(checkpoint / "adapter_model.safetensors"), model_revision=REVISION,
                   fresh_engine_mode="eager" if recovery is not None else "default",
                   config_sha256=digest(config), optimizer_step_sha256=digest((recovery or output) / "optimizer-step.json"),
                   source_run=plan.get("source_run", plan["run_id"]), recovered_folded_probe=recovery is not None and needs_folded)
    write_protected(reload_output / "comparison.json", receipt)
    return 0 if receipt["passed"] else 2


def check_recovery(plan, authorization, source_plan, original_step):
    step = json.loads(original_step)
    if (not authorization or authorization["run_id"] != plan["source_run"]
            or source_plan["phase"] != "one-update" or source_plan["run_id"] != plan["source_run"]
            or source_plan["screen_sha256"] != plan["screen_sha256"]
            or sha256(original_step).hexdigest() != plan["source_step_sha256"]
            or step["optimizer_updates"] != 1 or step.get("model_revision") != REVISION
            or set(step.get("adapter_files", ())) != set(ADAPTER_FILES)):
        raise ValueError("Recovery must name the one completed #196 optimizer update")
    return step


def modal_worker(plan, results, guard, deadline):
    # Resolve the evaluation helpers from the audited image. A serialized
    # submitter can otherwise carry its local checkout's absolute ROOT.
    from training.qwen9b_grpo_proof import run_worker as packaged_worker

    os.umask(0o077)
    output = Path("/proof-results") / plan["run_id"]
    output.mkdir()
    write_protected(output / "plan.json", plan)
    results.commit()
    code, error = 1, None
    try:
        if digest(Path("/opt/stock.tgz")) != WORKER:
            raise ValueError("The protected evaluator archive changed")
        check_screen((Path("/screen-results") / SCREEN_RUN / "9b/screening.json").read_bytes(), plan["screen_sha256"])
        recovery = None
        trainer_guard = guard
        if plan["phase"] == "reload-only":
            recovery = output.parent / plan["source_run"]
            check_recovery(plan, guard.get(STEP_KEY), json.loads((recovery / "plan.json").read_bytes()),
                           (recovery / "optimizer-step.json").read_bytes())
            trainer_guard = None
        deadline = min(deadline, time() + plan["job_minutes"] * 60 - 20)
        with TemporaryDirectory() as directory:
            code = packaged_worker(plan, results, trainer_guard, output, Path(directory), deadline, recovery=recovery)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(error, flush=True)
    finally:
        step = output / "optimizer-step.json"
        completed = json.loads(step.read_bytes())["optimizer_updates"] if step.is_file() else None
        write_protected(output / "terminal.json", {"run_id": plan["run_id"], "exit_code": code, "error": error,
                        "optimizer_updates": completed if completed is not None else
                        (None if (output / "optimizer-permit.json").is_file() else 0)})
        results.commit()
    return code


def main():
    if sys.argv[1:2] == ["trainer"]:
        restore = Path(sys.argv[4]) if len(sys.argv) == 5 else None
        train(Path(sys.argv[2]), Path(sys.argv[3]), restore=restore)
        return
    import modal
    from training.launch_modal import IMAGE
    from training.launch_modal_stock import package
    from training.modal_halo import STARTUP_SECONDS, check_workspace, credit_plan, dispatch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "submit"))
    cli.add_argument("plan", type=Path)
    cli.add_argument("--worker-archive", type=Path, help="exact original worker archive for a reload-only recovery")
    args = cli.parse_args()
    plan = json.loads(args.plan.read_bytes())
    check_plan(plan)
    if args.worker_archive is not None and plan["phase"] != "reload-only":
        cli.error("An existing worker archive can only be used for reload-only recovery")
    check_workspace()
    options = {"environment_name": "main", "version": 2}
    screen = modal.Volume.from_name(OUTPUT, **options)
    check_screen(b"".join(screen.read_file(f"/{SCREEN_RUN}/9b/screening.json")), plan["screen_sha256"])
    guard = modal.Dict.from_name("besmella-qwen-halo-reservations", environment_name="main")
    authorization = guard.get(STEP_KEY)
    proof = plan["phase"] == "one-update"
    gpus = 2
    if proof and authorization:
        raise ValueError("The only #196 optimizer step already has a durable permission")
    if not proof:
        results = modal.Volume.from_name(RESULT, **options)
        source = "/" + plan["source_run"]
        def read(name):
            return b"".join(results.read_file(f"{source}/{name}"))

        step = check_recovery(plan, authorization, json.loads(read("plan.json")), read("optimizer-step.json"))
        if any(sha256(read(f"update-state/{name}")).hexdigest() != step["adapter_files"][name] for name in ADAPTER_FILES):
            raise ValueError("The update snapshot failed its readback before the reload allocation")
        files = {Path(item.path).name for item in results.listdir(source)}
        gpus = 1 if "live-1.json" in files else 2
    cost = credit_plan(plan, gpus, cpu=CPU, memory_gib=GIB, require_validation=proof)
    print(json.dumps({"plan": plan, "cost": cost, "gpus": gpus}), flush=True)
    with TemporaryDirectory() as directory:
        bundle = args.worker_archive
        if bundle is None:
            bundle = Path(directory) / "worker.tgz"
            worker_digest = package(bundle)
        else:
            worker_digest = digest(bundle)
        if worker_digest != WORKER:
            raise ValueError("The stock evaluator archive differs from reviewed #190")
        if args.action == "preflight":
            return
        results = modal.Volume.from_name(RESULT, create_if_missing=True, **options)
        inputs = modal.Volume.from_name(INPUT, **options)
        app = modal.App(plan["run_id"])
        image = (modal.Image.from_registry(IMAGE).entrypoint([]).run_commands("python -m pip install --no-cache-dir modal==1.7.0")
                 .add_local_file(bundle, "/opt/stock.tgz", copy=True)
                 .run_commands("mkdir -p /opt/proof && tar -xzf /opt/stock.tgz -C /opt/proof")
                 .add_local_file(Path(__file__), ENTRY, copy=True)
                 .add_local_file(Path(__file__).with_name("screen_small_qwen.py"), "/opt/proof/training/screen_small_qwen.py", copy=True)
                 .env({"PYTHONPATH": "/opt/proof"}))
        job = app.function(image=image, gpu="H200" if gpus == 1 else "H200:2", cpu=CPU, memory=GIB * 1024, include_source=False,
                           timeout=plan["job_minutes"] * 60, startup_timeout=STARTUP_SECONDS,
                           scaledown_window=2, retries=0, max_containers=1, serialized=True,
                           volumes={"/frozen": inputs.with_mount_options(read_only=True),
                                    "/screen-results": screen.with_mount_options(read_only=True),
                                    "/proof-results": results})(modal_worker)
        raise SystemExit(dispatch(modal, plan, cost, app, job, (plan, results, guard), terminal_volume=results))


if __name__ == "__main__":
    main()
