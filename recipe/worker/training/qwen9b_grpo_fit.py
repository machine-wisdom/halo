"""Launch the reviewed #202 cold Qwen3.5-9B fit with in-allocation serving checks."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quran_fuzzy import configure_confidence
from quran_prefix_display import QURAN_DISPLAY_POLICY
from training.fit_mixture import resume_batches
from training.fit_pool import POOL_FILES, load_mixture
from training.production_grpo import LEARNING_RATE, digest, require_composite_adapter, validate_attempt_position
from training.qwen9b_fit_trainer import (
    ACKNOWLEDGMENT, ADMISSION, ATTEMPT_LIMIT, PAUSE_STEP, TARGET_UPDATES,
    ready_for_comparison, replace_protected, train, verify_checkpoint,
)
from training.qwen9b_grpo_proof import (
    CONFIG, MODEL, REVISION, TEMPLATE, check_native_parser, fixed_probes, measured_probe, parser_preflight, proof_values,
    stop_process, wait_for_server,
)
from training.screen_small_qwen import CONTEXT, EXPERIMENT, INPUT, ROOT, prepare_shared
from training.stock_grpo import CALIBRATION_EPISODES, encoded, load_pool, read_experiment, require_sha, source_files, verify_code_inputs
from training.verify_v3_adapter import ADAPTER_ALIAS, STOCK_ALIAS, fresh_engine, write_protected

ROUTE = "qwen9b-grpo-fit"
RESULT = "besmella-qwen9b-fit-results"
ENTRY = "/opt/fit/training/qwen9b_grpo_fit.py"
ARCHIVE = "ab330ac785c7fea248ed9e50db822d6537504263c3d6181323309379224b3914"
REPAIR = "d31981a90e5041cd13f6db10469cee8d3ba12aac"
MATCHER_COMMIT = "b77c95f759646ae96654c2b05da30aba9c141348"
PROVENANCE_COMMIT = "20e3abc815ed3242fcf35f0bbf2e414ec5727822"
DETACHED_COMMIT = "7c62181db90306b2c71c9c25a9bec48b44249936"
MATCHER = "2fcb303f3112f46c4c6c31d21fc5ab18b32d5dac3d9e8013eb2a4185810c23fc"
PANEL_WORKER = "34dbceb25686495f59488ad778fdbb42f87e4d44b7dd415c76a24a5b21e382ee"
PANEL_RECEIPT = "3c10663491cf662132d44c592f8f73dc9867a4e09bd65ec2c1a3160ec4f3d213"
REWARD = "38e0fa253d785dea824a287b6e774639f3fee4ea7c592e560c7dffba6c7eae86"
BINDER = "fbbc33e5207fbe28346b385a19fdf0e53efd11078b1d52f141c87b2eb3897cbb"
DISPLAY = QURAN_DISPLAY_POLICY
RESOLVED_MATCHER = {"enabled": True, "method": "iou", "minimum_words": 4,
                    "minimum_iou_percent": 80, "runner_up_iou_percent": 45}
PROBES = "11c005914c13b97837156209103f878e99caecc0e1f8939d9d7393f485f4b580"
PROOF_ADAPTER = "6c031be51e27ce660f3c863f7abd08d9d656af716fafbb8ed075b48abccf32e7"
PROOF_COMPARISONS = {
    "bg196-qwen9b-proof-a03": "8f8286b5cb61b92f9d7958b73da63f2f8cfa7bdf932c5a68c55a59e654f01031",
    "bg196-qwen9b-proof-reload-a01": "d5d5967bd633ae7d849c575acd605f11de540dde27f6a7e6bf5f1ef844395b1e",
}
LIVE_GPU_FRACTION = "0.48"
FRESH_GPU_FRACTION = "0.38"
COSINE_FLOOR = 0.05
CPU = 16
GIB = 96
MIXTURE_PINS = {"pool_sha256", "schedule_sha256", "trainer_code_sha256"}
FIT_OVERLAYS = ("qwen9b_grpo_fit.py", "qwen9b_fit_trainer.py", "qwen9b_grpo_proof.py",
                "screen_small_qwen.py", "fit_mixture.py", "fit_pool.py")
MIXTURE_OVERLAYS = (*FIT_OVERLAYS, "incremental_environment.py")


def run_family(run_id):
    match = re.fullmatch(r"(bg(?:202|208)-qwen9b-fit)-[a-z0-9-]+", run_id)
    return match[1] if match else None


def trainer_code_sha():
    overlay = {name: digest(Path(__file__).with_name(name)) for name in MIXTURE_OVERLAYS}
    return sha256(encoded(overlay)).hexdigest()


def check_plan(plan):
    required = {"route", "phase", "environment", "run_id", "workspace", "job_minutes", "reviewed_commit",
                "funding_checked_at", "eligible_credit_usd", "other_reservations_usd", "fit_allowance_usd",
                "validation_reserve_usd", "storage_gib_months", "egress_gib"}
    resume = {"resume_run_id", "resume_step", "resume_sha256"}
    family = run_family(plan["run_id"])
    if family == "bg208-qwen9b-fit":
        required |= MIXTURE_PINS
    if (set(plan) not in (required, required | resume)
            or (plan["route"], plan["phase"], plan["workspace"], plan["environment"]) != (ROUTE, "fit", "timeleft", "main")
            or family is None
            or not re.fullmatch(r"[a-f0-9]{40}", plan["reviewed_commit"])):
        raise ValueError("Use the authorized 9B fit route and exact reviewed merge")
    for pin in MIXTURE_PINS & plan.keys():
        require_sha(plan[pin])
    if resume <= plan.keys():
        if (run_family(plan["resume_run_id"]) != family
                or plan["resume_run_id"] == plan["run_id"]
                or type(plan["resume_step"]) is not int or plan["resume_step"] not in range(PAUSE_STEP, TARGET_UPDATES, 5)
                or not re.fullmatch(r"[a-f0-9]{64}", plan["resume_sha256"])):
            raise ValueError("Bind a resume to a prior complete checkpoint from the same fit series")
    if float(plan["validation_reserve_usd"]) < 17.5:
        raise ValueError("Retain the paired evaluation earmark")


def check_checkout(plan):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    sha = plan["reviewed_commit"]
    ancestors = (REPAIR, MATCHER_COMMIT, PROVENANCE_COMMIT)
    if "schedule_sha256" in plan:
        ancestors += (DETACHED_COMMIT,)
    if (git("rev-parse", "HEAD") != sha or sha not in git("rev-list", "--first-parent", "origin/main").splitlines()
            or git("status", "--porcelain", "--untracked-files=no", "--", ".")
            or any(subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", pin, sha]).returncode
                   for pin in ancestors)):
        raise ValueError("Use clean integrated main with the reviewed matcher, provenance and applicable launcher")


def check_load_gate(proof, work):
    """Read existing #196 bytes on CPU before booking the fit."""
    def read(run, name):
        return b"".join(proof.read_file(f"/{run}/{name}"))

    checks = {}
    for run, expected in PROOF_COMPARISONS.items():
        raw = read(run, "fresh-reload/comparison.json")
        if sha256(raw).hexdigest() != expected:
            raise ValueError("The comparison changed after the owner-reviewed readback")
        comparison = json.loads(raw)
        tokens = [token for group in comparison["comparisons"] for token in group["tokens"]]
        if len(tokens) != 816 or comparison["adapter_sha256"] != PROOF_ADAPTER:
            raise ValueError("Expected the original 816 matched positions and adapter")
        # Verified live repeats are exact, so the saved max range is also the fresh max range.
        count = sum(abs(t["reload_delta"]) > 3 * t["repeatability_range"] for t in tokens)
        if count <= 0:
            raise ValueError("No measurable fresh movement matches the owner gate")
        checks[run] = {"comparison_sha256": expected, "fresh_above_repeat_range": count, "matched_positions": 816}
    original = "bg196-qwen9b-proof-a03"
    step = json.loads(read(original, "optimizer-step.json"))
    terminal = json.loads(read(original, "terminal.json"))
    if (step["optimizer_updates"] != 1 or terminal["optimizer_updates"] != 1
            or step["changed_full_attention_layers"] <= 0 or step["model_revision"] != REVISION
            or step["adapter_files"]["adapter_model.safetensors"] != PROOF_ADAPTER):
        raise ValueError("The saved proof does not bind one real optimizer update and changed tensors")
    adapter = work / "proof-adapter.safetensors"
    adapter.write_bytes(read(original, "checkpoint-1/adapter_model.safetensors"))
    if digest(adapter) != PROOF_ADAPTER:
        raise ValueError("The protected source adapter bytes differ")
    require_composite_adapter(adapter)
    return {"proof_adapter_sha256": PROOF_ADAPTER, "trials": checks, "decision": "load_gate_passed"}


def fit_matcher(root):
    confidence = configure_confidence({})
    resolved = {"enabled": True, "method": confidence.method, **vars(confidence)}
    if digest(root / "quran_fuzzy.py") != MATCHER or resolved != RESOLVED_MATCHER:
        raise ValueError("The installed matcher does not resolve to the registered ordered-IoU defaults")
    return resolved


def fit_experiment(frozen, root):
    base = read_experiment(frozen / "experiment.json", EXPERIMENT)
    experiment = {**base, "quran_display_policy": DISPLAY, "quran_fuzzy": {}, "reward_sha256": REWARD}
    fit_matcher(root)
    verify_code_inputs(experiment, root)
    if digest(root / "serving/source_render.py") != BINDER:
        raise ValueError("The installed source binder is not the reviewed repair")
    source_files(frozen / "source", experiment)
    sections, controls = load_pool(frozen / "pool", experiment)
    validate_attempt_position(ATTEMPT_LIMIT, len(sections["training"]))
    return experiment, sections, controls


def compare_direction(fixed, live_stock, live_fit, fresh_stock, fresh_fit):
    """Compare signed deltas at fixed positions. No closeness or per-probe voting."""
    pairs, filtered = [], []
    range_by_arm = [[], [], [], []]
    for probe, *arms in zip(fixed, live_stock, live_fit, fresh_stock, fresh_fit, strict=True):
        keys = {f"position:{i}:token:{probe['token_ids'][i]}"
                for i in range(probe["first_scored_token"], len(probe["token_ids"]))}
        for arm in arms:
            if ((arm["episode_id"], arm["kind"]) != (probe["episode_id"], probe["kind"])
                    or len(arm["replicates"]) != 3
                    or any(replica.keys() != keys for replica in arm["replicates"])):
                raise ValueError("Serving measurements must match all fixed tokens and three repeats")
        for key in sorted(keys):
            batches = [[r[key] for r in arm["replicates"]] for arm in arms]
            if not all(math.isfinite(v) for batch in batches for v in batch):
                raise ValueError("Nonfinite log-probability in the checkpoint probe")
            means = [sum(batch) / 3 for batch in batches]
            ranges = [max(batch) - min(batch) for batch in batches]
            for histogram, span in zip(range_by_arm, ranges, strict=True):
                histogram.append(span)
            live, fresh = means[1] - means[0], means[3] - means[2]
            pairs.append((live, fresh))
            noise = max(3 * max(ranges), 1e-5)
            filtered.append((live if abs(live) > noise else 0, fresh if abs(fresh) > noise else 0))
    if len(pairs) != 816:
        raise ValueError("The predeclared probe contains exactly 816 matched token positions")

    def report(rows):
        left, right = zip(*rows)
        product = math.hypot(*left) * math.hypot(*right)
        both = [(x, y) for x, y in rows if x and y]
        return {"cosine": math.fsum(x*y for x, y in rows) / product if product else None,
                "same_sign": sum((x > 0) == (y > 0) for x, y in both), "both_nonzero": len(both),
                "live_nonzero": sum(x != 0 for x in left), "fresh_nonzero": sum(y != 0 for y in right)}

    raw, sensitivity = report(pairs), report(filtered)
    excluded = set(sorted(range(len(pairs)), key=lambda i: abs(pairs[i][0] * pairs[i][1]), reverse=True)[:10])
    trimmed = report([point for i, point in enumerate(pairs) if i not in excluded])
    return {"positions": len(pairs), "arithmetic_mean_repeats": 3, "temperature": 0, "raw": raw,
            "floor_filtered": sensitivity, "without_ten_largest_absolute_products": trimmed,
            "repeatability": {
                arm: {"max_range": max(spans), "mean_range": math.fsum(spans) / len(spans),
                      "changed": sum(span > 0 for span in spans), "range_gt_1e_5": sum(span > 1e-5 for span in spans)}
                for arm, spans in zip(("live_stock", "live_fit", "fresh_stock", "fresh_fit"), range_by_arm, strict=True)},
            "raw_cosine_floor": COSINE_FLOOR,
            "agreed": raw["cosine"] is not None and raw["cosine"] > COSINE_FLOOR
            and sensitivity["cosine"] is not None}


def fresh_entry(vllm, work):
    wrapper = work / "vllm-fit-fresh"
    if not wrapper.exists():
        wrapper.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            'args = sys.argv[1:]\n'
            'index = args.index("--gpu-memory-utilization")\n'
            f'args[index + 1] = {FRESH_GPU_FRACTION!r}\n'
            f'os.execv({str(vllm)!r}, [{str(vllm)!r}, *args, "--enforce-eager"])\n'
        )
        wrapper.chmod(0o700)
    return wrapper


def measure_checkpoint(output, checkpoint, step, model, template, vllm, work):
    ready = output / f"checkpoint-{step}-probe-ready.json"
    expected = ready_for_comparison(output, step, checkpoint / "production.json")
    if json.loads(ready.read_bytes()) != expected:
        raise ValueError("The serving request does not bind the durable adapter, live weights and probe")
    trace = output / f"fresh-{step}"
    trace.mkdir()
    fixed = json.loads((output / "fixed-probes.json").read_bytes())
    with fresh_engine(str(fresh_entry(vllm, work)), model, checkpoint, template, trace, matched_logits=True) as port:
        stock = measured_probe(port, STOCK_ALIAS, fixed)
        adapter = measured_probe(port, ADAPTER_ALIAS, fixed)
    traces = {"fresh_stock_sha256": write_protected(trace / "stock.json", stock),
              "fresh_adapter_sha256": write_protected(trace / "adapter.json", adapter)}
    live = [json.loads((output / f"live-{i}.json").read_bytes()) for i in (0, step)]
    result = compare_direction(fixed, *live, stock, adapter)
    pending = output / f".checkpoint-{step}-direction.pending.json"
    write_protected(pending, {**result, **expected, **traces, "adapter_sha256": digest(checkpoint / "adapter_model.safetensors")})
    pending.rename(output / f"checkpoint-{step}-direction.json")


def restore_fit(plan, output, pins):
    if "resume_run_id" not in plan:
        return None
    previous = output.parent / plan["resume_run_id"]
    step = plan["resume_step"]
    checkpoint = previous / f"checkpoint-{step}"
    manifest = verify_checkpoint(checkpoint, pins, plan["resume_sha256"])
    validate_attempt_position(manifest["history"][-1]["step"], pins["training_rows"])
    if digest(previous / "fixed-probes.json") != digest(output / "fixed-probes.json"):
        raise ValueError("Resume probes differ from the original fit")
    shutil.copyfile(previous / "live-0.json", output / "live-0.json")
    gate = previous / "checkpoint-5-direction.json"
    if gate.is_file():
        receipt = json.loads(gate.read_bytes())
        checkpoint_5 = previous / "checkpoint-5"
        evidence = ready_for_comparison(previous, PAUSE_STEP, checkpoint_5 / "production.json")
        if receipt.get("agreed") is not True or any(receipt.get(key) != value for key, value in evidence.items()):
            raise ValueError("No agreeing checkpoint 5 receipt authorizes this resume")
        verify_checkpoint(checkpoint_5, pins, evidence["checkpoint_sha256"])
        shutil.copytree(checkpoint_5, output / "checkpoint-5")
        shutil.copyfile(previous / "live-5.json", output / "live-5.json")
        shutil.copyfile(gate, output / gate.name)
    elif step != PAUSE_STEP:
        raise ValueError("No checkpoint after five can resume without the passing prior gate")
    else:
        shutil.copytree(checkpoint, output / "checkpoint-5")
    with (output / "updates.jsonl").open("x") as stream:
        for row in manifest["history"]:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    return checkpoint


def supervise(child, result, output, model, template, vllm, work, deadline, resume):
    committed_at = time()
    while time() < deadline:
        code = child.poll()
        admitted, ack = output / ADMISSION, output / ACKNOWLEDGMENT
        if admitted.is_file():
            raw = admitted.read_bytes()
            if not ack.is_file() or raw != ack.read_bytes():
                result.commit()
                replace_protected(ack, json.loads(raw))
        for step in (PAUSE_STEP, TARGET_UPDATES):
            if ((output / f"checkpoint-{step}-probe-ready.json").is_file()
                    and not (output / f"checkpoint-{step}-direction.json").exists()):
                # Protect the complete checkpoint before starting the fresh-serving check.
                result.commit()
                checkpoint = resume if resume is not None and resume.name == f"checkpoint-{step}" else output / f"checkpoint-{step}"
                if not checkpoint.is_dir():
                    raise ValueError("No persisted checkpoint for the serving comparison")
                if deadline - time() < 650:
                    raise TimeoutError("Reservation near expiration with a durable fit checkpoint")
                measure_checkpoint(output, checkpoint, step, model, template, vllm, work)
                result.commit()
        if code is not None:
            gate = output / "checkpoint-5-direction.json"
            if gate.is_file() and json.loads(gate.read_bytes()).get("agreed") is False:
                return 2
            return code
        if time() - committed_at >= 20:
            result.commit()
            committed_at = time()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    raise TimeoutError("The fit reached its prepaid reservation deadline")


def fit_values(halo, frozen, model, work, template, dataset, experiment, resume):
    os.environ["CAPTION_STOCK_EXPERIMENT_SHA256"] = EXPERIMENT
    values = proof_values(halo, frozen, model, work / "nli", work / "trainer", template, dataset)
    values["environment_kwargs"]["stock_experiment"] = experiment
    values["environment_kwargs"]["audit_sampled_actions"] = False
    values.update(max_steps=ATTEMPT_LIMIT, save_strategy="steps", save_steps=ATTEMPT_LIMIT + 1,
                  save_total_limit=2, save_only_model=False, ignore_data_skip=False, early_stop_on_skipped_updates=False)
    values.pop("early_stop_patience", None)
    if resume is not None:
        values["resume_from_checkpoint"] = str(resume)
    return values


def run_fit(plan, result, output, work, deadline):
    import yaml
    from datasets import Dataset, DatasetDict
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from passage_run import request
    from training.stock_runtime import meaning_episode

    frozen = Path("/frozen")
    experiment, sections, _ = fit_experiment(frozen, ROOT)
    original_probe_records = {row["id"]: row for row in sections["training"]}
    mixture = "schedule_sha256" in plan
    records, schedule = (load_mixture(Path("/balanced"), plan["pool_sha256"], plan["schedule_sha256"])
                         if mixture else (sections["training"], None))
    if mixture and trainer_code_sha() != plan["trainer_code_sha256"]:
        raise ValueError("The installed trainer overlays differ from the reviewed submission")
    dataset = work / "dataset"
    prepare_shared(work, output)
    halo, model = work / "halo", work / "model"
    shim = work / "nccl_compat"
    transport = shim / "halo/weight_sync/transport"
    transport.mkdir(parents=True)
    for name in ("halo", "halo/weight_sync"):
        (shim / name / "__init__.py").touch()
    (transport / "nccl_library.py").write_text("from vllm.distributed.device_communicators.pynccl_wrapper import *\n")
    snapshot_download(MODEL, revision=REVISION, local_dir=model,
                      allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])
    template = output / "chat.jinja"
    bundled = json.loads((model / "tokenizer_config.json").read_bytes()).get("chat_template")
    template.write_text(bundled if bundled else (model / "chat_template.jinja").read_text())
    if digest(template) != TEMPLATE or digest(model / "config.json") != CONFIG:
        raise ValueError("The training model and native qwen3_xml template differ from the pinned 9B route")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    probe_sha = write_protected(output / "fixed-probes.json",
                               fixed_probes([original_probe_records[key] for key in CALIBRATION_EPISODES],
                                            experiment, tokenizer, template.read_text()))
    if probe_sha != PROBES:
        raise ValueError("Match the original 816-position probe exactly")
    weights = {item.name: digest(item) for item in sorted(model.glob("*.safetensors"))}
    if not weights:
        raise ValueError("The pinned model has no weights")
    exp_sha = write_protected(output / "experiment.json", experiment)
    pins = {"model": MODEL, "model_revision": REVISION, "weight_sha256s": weights, "model_config_sha256": CONFIG,
            "chat_template_sha256": TEMPLATE, "tool_call_parser": "qwen3_xml", "fit_commit": plan["reviewed_commit"],
            "experiment_sha256": exp_sha, "a02_experiment_sha256": EXPERIMENT, "repair_commit": REPAIR,
            "native_worker_sha256": ARCHIVE, "paired_serving_worker_sha256": PANEL_WORKER, "binder_sha256": BINDER,
            "matcher_commit": MATCHER_COMMIT, "matcher_sha256": MATCHER, "matcher_provenance_commit": PROVENANCE_COMMIT,
            "paired_receipt_module_sha256": PANEL_RECEIPT, "quran_fuzzy": {}, "quran_fuzzy_resolved": fit_matcher(ROOT),
            "reward_sha256": REWARD, "display_policy": DISPLAY, "pool_sha256": experiment["pool_sha256"],
            "source_index_sha256": experiment["source_index_sha256"], "training_rows": len(records),
            "training_world_size": 1, "passages_per_update": 8, "draws_per_passage": 4,
            "learning_rate": LEARNING_RATE, "target": TARGET_UPDATES, "attempt_limit": ATTEMPT_LIMIT,
            "probe_sha256": probe_sha, "direction_cosine_floor": COSINE_FLOOR,
            "live_gpu_memory_fraction": LIVE_GPU_FRACTION, "fresh_gpu_memory_fraction": FRESH_GPU_FRACTION}
    if mixture:
        pins.update({key: plan[key] for key in MIXTURE_PINS})
    write_protected(output / "pins.json", pins)
    resume = restore_fit(plan, output, pins)
    values = fit_values(halo, frozen, model, work, template, dataset, experiment, resume)
    if mixture:
        by_id = {row["id"]: row for row in records}
        batches = schedule["attempts"]
        if resume is not None:
            history = json.loads((resume / "production.json").read_bytes())["history"]
            admission = json.loads((resume.parent / ADMISSION).read_bytes())
            if admission["schedule_sha256"] != plan["schedule_sha256"] or len(history) == 0:
                raise ValueError("The previous attempt admissions do not bind this schedule")
            batches = resume_batches(batches, history, admission["attempt"])
            if len(batches) == len(history):
                raise ValueError("The previous fit consumed all 60 scheduled attempts")
            write_protected(output / ADMISSION, admission)
        records = [by_id[episode_id] for batch in batches for episode_id in batch["ids"]]
        write_protected(output / "trainer-batches.json", batches)
        values.update(max_steps=len(batches), shuffle_dataset=False)
    DatasetDict({"train": Dataset.from_list([
        {"prompt": row["prompt"], "record": json.dumps(meaning_episode(row))} for row in records
    ])}).save_to_disk(str(dataset))
    config = output / "frozen-config.yaml"
    config.write_text(yaml.safe_dump(values))
    python, vllm = work / "vllm/bin/python", work / "vllm/bin/vllm"
    check_native_parser(python, MODEL, model, template, "qwen3_xml")

    shared = json.loads((output / "shared-setup.json").read_bytes())
    patches = halo / "docker/vllm/patches"
    serving_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "PYTHONPATH": f"{patches}:{shim}",
                   "VLLM_NCCL_SO_PATH": shared["nccl_path"], "VLLM_SERVER_DEV_MODE": "1",
                   "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
    training_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "RAY_TMPDIR": str(work),
                    "PYTHONPATH": f"{halo}:{ROOT}", "PATH": str(work / "bin") + os.pathsep + os.environ["PATH"]}
    os.environ.update(CUDA_VISIBLE_DEVICES="1", PYTHONPATH=str(patches))
    server = [str(vllm), "serve", str(model), "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", "8000",
              "--tensor-parallel-size", "1", "--max-model-len", str(CONTEXT), "--max-num-batched-tokens", str(CONTEXT),
              "--max-num-seqs", "8", "--gpu-memory-utilization", LIVE_GPU_FRACTION, "--enforce-eager", "--dtype", "bfloat16",
              "--generation-config", "vllm", "--enable-prefix-caching", "--enable-auto-tool-choice",
              "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3", "--chat-template", str(template),
              "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
              "--weight-transfer-config", '{"backend":"nccl"}']
    engine = trainer = None
    try:
        with (output / "vllm.log").open("xb") as log:
            engine = subprocess.Popen(server, stdout=log, stderr=subprocess.STDOUT, env=serving_env)
        wait_for_server(engine)
        write_protected(output / "tool-preflight.json", parser_preflight(MODEL, TEMPLATE, request, "qwen3_xml"))
        subprocess.run(["ray", "start", "--head", "--node-ip-address=127.0.0.1", "--port=6379", "--num-cpus=12",
                        "--num-gpus=0", "--include-dashboard=false", "--disable-usage-stats"], env=training_env, check=True)
        try:
            args = ["torchrun", "--standalone", "--nproc_per_node=1", ENTRY, "trainer", str(output), str(config)]
            if resume is not None:
                args.append(str(resume))
            with (output / "trainer.log").open("xb") as log:
                trainer = subprocess.Popen(args, cwd=halo, env=training_env, stdout=log, stderr=subprocess.STDOUT)
            return supervise(trainer, result, output, model, template, vllm, work, deadline, resume)
        finally:
            stop_process(trainer)
            subprocess.run(["ray", "stop", "--force"], env=training_env, check=False)
    finally:
        stop_process(engine)
        result.commit()


def modal_worker(plan, result, load, deadline):
    from training.qwen9b_grpo_fit import run_fit as installed_fit

    os.umask(0o077)
    output = Path("/fit-results") / plan["run_id"]
    output.mkdir()
    write_protected(output / "plan.json", plan)
    write_protected(output / "cpu-load-gate.json", load)
    result.commit()
    code, error = 1, None
    try:
        if digest(Path("/opt/stock.tgz")) != ARCHIVE:
            raise ValueError("The mounted evaluator archive does not match the repaired release")
        deadline = min(deadline, time() + plan["job_minutes"] * 60 - 120)
        with TemporaryDirectory() as directory:
            code = installed_fit(plan, result, output, Path(directory), deadline)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(error, flush=True)
    finally:
        history = output / "updates.jsonl"
        rows = [json.loads(row) for row in history.read_text().splitlines()] if history.is_file() else []
        complete = rows[-1]["completed"] if rows else 0
        final = output / "checkpoint-30-direction.json"
        if code == 0 and (complete != TARGET_UPDATES or not final.is_file()):
            code, error = 1, "Run ended without 30 completed updates and the final fresh-serving receipt"
        if code == 2:
            error = "Checkpoint 5 showed no positive directional agreement under the prespecified rule"
        counts = Counter(row["disposition"] for row in rows)
        write_protected(output / "terminal.json", {"run_id": plan["run_id"], "exit_code": code, "error": error,
                        "optimizer_updates": complete, "attempts": len(rows), "dispositions": counts})
        result.commit()
    return code


def main():
    if sys.argv[1:2] == ["trainer"]:
        resume = Path(sys.argv[4]) if len(sys.argv) == 5 else None
        raise SystemExit(train(Path(sys.argv[2]), Path(sys.argv[3]), resume))
    import modal
    from training.launch_modal import IMAGE
    from training.modal_halo import STARTUP_SECONDS, check_workspace, credit_plan, dispatch, stage_inputs

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "submit"))
    cli.add_argument("plan", type=Path)
    cli.add_argument("worker_archive", type=Path)
    cli.add_argument("--pool-dir", type=Path, help="Verified #208 private pool and schedule")
    args = cli.parse_args()
    plan = json.loads(args.plan.read_bytes())
    check_plan(plan)
    check_checkout(plan)
    mixture = "schedule_sha256" in plan
    if mixture != (args.pool_dir is not None):
        raise ValueError("The #208 fit requires its own pinned training pool")
    if mixture:
        load_mixture(args.pool_dir, plan["pool_sha256"], plan["schedule_sha256"])
        if trainer_code_sha() != plan["trainer_code_sha256"]:
            raise ValueError("The trainer overlay hashes differ from the reviewed submission")
    check_workspace()
    if digest(args.worker_archive) != ARCHIVE:
        raise ValueError("Use the exact approved native worker archive")
    options = {"environment_name": "main", "version": 2}
    proof = modal.Volume.from_name("besmella-qwen9b-route-proof", **options)
    with TemporaryDirectory() as directory:
        load = check_load_gate(proof, Path(directory))
    ledger = modal.Dict.from_name("besmella-qwen-halo-reservations", environment_name="main")
    if ledger.get("active-fit") is not None:
        raise ValueError("The active fit must reconcile before any #202 reservation")
    cost = credit_plan(plan, 2, cpu=CPU, memory_gib=GIB)
    print(json.dumps({"plan": plan, "cost": cost, "cpu_gate": load, "result_volume": RESULT}), flush=True)
    if args.action == "preflight":
        return
    inputs = modal.Volume.from_name(INPUT, **options)
    result = modal.Volume.from_name(RESULT, create_if_missing=True, **options)
    volumes = {"/frozen": inputs.with_mount_options(read_only=True), "/fit-results": result}
    if mixture:
        name = "besmella-bg208-" + plan["schedule_sha256"][:24]
        pool = modal.Volume.from_name(name, create_if_missing=True, **options)
        files = {name: args.pool_dir / name for name in POOL_FILES | {"manifest.json", "schedule.json"}}
        stage_inputs(pool, files, name)
        stage_inputs(pool, files, name)  # Read back every new staged object before claiming compute.
        volumes["/balanced"] = pool.with_mount_options(read_only=True)
    app = modal.App(plan["run_id"])
    image = (modal.Image.from_registry(IMAGE).entrypoint([])
             .run_commands("python -m pip install --no-cache-dir modal==1.7.0")
             .add_local_file(args.worker_archive, "/opt/stock.tgz", copy=True)
             .run_commands("mkdir -p /opt/fit && tar -xzf /opt/stock.tgz -C /opt/fit"))
    for filename in MIXTURE_OVERLAYS if mixture else FIT_OVERLAYS:
        image = image.add_local_file(Path(__file__).with_name(filename), f"/opt/fit/training/{filename}", copy=True)
    image = image.env({"PYTHONPATH": "/opt/fit"})
    worker = app.function(image=image, gpu="H200:2", cpu=CPU, memory=GIB * 1024, include_source=False,
                          timeout=plan["job_minutes"] * 60, startup_timeout=STARTUP_SECONDS,
                          scaledown_window=2, retries=0, max_containers=1, serialized=True,
                          volumes=volumes)(modal_worker)
    raise SystemExit(dispatch(modal, plan, cost, app, worker, (plan, result, load), detach=True))


if __name__ == "__main__":
    main()
