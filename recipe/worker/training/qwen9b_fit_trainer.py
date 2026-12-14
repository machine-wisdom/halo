"""Halo callbacks and checkpoint receipts for the one-trainer-rank #202 route."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time

from training.fit_mixture import PlannedSampler, require_planned_batch
from training.production_grpo import (
    MIN_PASSAGES, SAVE_INTERVAL, account, digest, inventory, require_composite_adapter, sampled_passages, summarize_groups,
)
from training.qwen9b_grpo_proof import MODEL, factor_state, local_tensor, measured_probe
from training.stock_grpo import lookup_variation
from training.verify_v3_adapter import write_protected

TARGET_UPDATES = 30
ATTEMPT_LIMIT = 60
PAUSE_STEP = 5
TRAJECTORIES = 4
GATE_WAIT_SECONDS = 900
ADMISSION = "attempt-admitted.json"
ACKNOWLEDGMENT = "attempt-committed.json"


def replace_protected(path, data):
    staged = path.with_suffix(".pending")
    write_protected(staged, data)
    staged.replace(path)


def admit_attempt(output, attempt, schedule_sha):
    receipt = {"attempt": attempt, "schedule_sha256": schedule_sha}
    replace_protected(output / ADMISSION, receipt)
    ack = output / ACKNOWLEDGMENT
    deadline = monotonic() + GATE_WAIT_SECONDS
    while monotonic() < deadline:
        if ack.is_file() and json.loads(ack.read_bytes()) == receipt:
            return
        sleep(0.25)
    raise TimeoutError("The planned attempt was not committed before rollouts")


def record_lookup_group(group, results, metrics_key, outcomes_key):
    valid_outcomes = []
    evaluated, calls, unsafe = 0, 0, 0
    for result in results:
        info = result.trajectory.info
        metrics = info.get(metrics_key, {})
        if "lookup_calls" in metrics and "unsafe_displays" in metrics:
            evaluated += 1
            calls += metrics["lookup_calls"]
            unsafe += metrics["unsafe_displays"]
        if result.counts_toward_baseline:
            valid_outcomes.append(info[outcomes_key])
    group.update({"evaluated_rollouts": evaluated, "lookup_calls": calls, "unsafe_displays": unsafe,
                  "verified_lookup_outcomes": valid_outcomes,
                  "verified_lookup_variation": lookup_variation(valid_outcomes) if len(valid_outcomes) >= 2 else None})


def require_single_rank_checkpoint(files):
    required = {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "scheduler.pt", "rng_state.pth"}
    optimizer = {"optimizer.pt", "optimizer.bin"} & files.keys()
    sharded = {"optimizer_meta.pt", "optimizer_shard_00000.pt"} <= files.keys()
    if not required <= files.keys() or not (optimizer or sharded):
        raise ValueError("Checkpoint lacks complete one-rank LoRA, scheduler, optimizer or RNG state")


def verify_checkpoint(directory, pins, receipt_sha=None):
    require_composite_adapter(directory / "adapter_model.safetensors")
    receipt = directory / "production.json"
    if receipt_sha is not None and digest(receipt) != receipt_sha:
        raise ValueError("Checkpoint digest differs from the resume plan")
    manifest = json.loads(receipt.read_bytes())
    files, history = manifest["files"], manifest["history"]
    require_single_rank_checkpoint(files)
    end = history[-1]
    if (manifest["pins"] != pins or inventory(directory) != files or end["disposition"] != "completed"
            or end["completed"] not in range(SAVE_INTERVAL, TARGET_UPDATES + 1, SAVE_INTERVAL)
            or directory.name != f"checkpoint-{end['completed']}"
            or json.loads((directory / "trainer_state.json").read_bytes())["global_step"] != end["step"]
            or end["step"] != len(history)
            or end["completed"] != sum(row["disposition"] == "completed" for row in history)):
        raise ValueError("Checkpoint state, training journal and pinned inputs do not agree")
    return manifest


def publish_checkpoint(checkpoint, output, history, pins):
    from training.persist_adapter import save_adapter

    end = history[-1]
    destination = output / f"checkpoint-{end['completed']}"
    if destination.exists():
        raise FileExistsError(destination)
    require_composite_adapter(checkpoint / "adapter_model.safetensors")
    with TemporaryDirectory(dir=output, prefix=".checkpoint-") as work:
        stage = Path(work) / destination.name
        shutil.copytree(checkpoint, stage)
        adapter = Path(work) / "adapter"
        if not save_adapter(checkpoint, adapter):
            raise ValueError("Expected a changed serving adapter")
        receipt = json.loads((adapter / "receipt.json").read_bytes())
        write_protected(stage / "receipt.json", {**receipt, "step": end["completed"]})
        write_protected(stage / "production.json", {"history": history, "pins": pins, "files": inventory(stage)})
        verify_checkpoint(stage, pins)
        stage.rename(destination)
    return destination


def ready_for_comparison(output, step, manifest):
    live = output / f"live-{step}.json"
    return {"step": step, "checkpoint_sha256": digest(manifest),
            "live_sha256": digest(live), "stock_sha256": digest(output / "live-0.json"),
            "probe_sha256": digest(output / "fixed-probes.json")}


def wait_for_direction(output, expected):
    receipt = output / "checkpoint-5-direction.json"
    deadline = monotonic() + GATE_WAIT_SECONDS
    while not receipt.is_file():
        if monotonic() >= deadline:
            raise TimeoutError("Checkpoint 5 is durable and still needs a serving direction receipt")
        sleep(1)
    gate = json.loads(receipt.read_bytes())
    if any(gate.get(key) != value for key, value in expected.items()) or type(gate.get("agreed")) is not bool:
        raise ValueError("Checkpoint 5 direction receipt does not match the held checkpoint")
    return gate["agreed"]


class NoDirectionalAgreement(Exception):
    """The checkpoint-5 gate measured no useful same-direction change."""


def train(output, config, resume):
    import sys
    import torch
    from transformers import TrainerCallback

    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo import environmental
    from training import incremental_environment
    from training.v3_training_monitor import append_update

    pins = json.loads((output / "pins.json").read_bytes())
    probes = json.loads((output / "fixed-probes.json").read_bytes())
    batches_path = output / "trainer-batches.json"
    batches = json.loads(batches_path.read_bytes()) if batches_path.is_file() else None

    class Receipts(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self.factors = factor_state(model)
            if resume is None and any(
                torch.count_nonzero(local_tensor(parameter)).item()
                for parameter, row in self.factors.values() if row["factor"] == "B"
            ):
                raise ValueError("A cold fit must start with zero B factors")

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            trainer = self.trainer
            if trainer.completed >= PAUSE_STEP and not trainer.gate_passed:
                raise ValueError("Refuse an optimizer attempt beyond checkpoint 5 without verified agreement")
            groups = trainer.groups
            distinct = {group["passage"][0] for group in groups}
            if len(groups) != MIN_PASSAGES or len(distinct) != MIN_PASSAGES:
                raise ValueError("The optimizer batch needs eight distinct eligible training passages")

            def finite_grad(parameter):
                return parameter.grad is None or bool(torch.isfinite(local_tensor(parameter.grad)).all())

            if not all(finite_grad(parameter) for parameter, _ in self.factors.values()):
                raise ValueError("A nonfinite LoRA gradient cannot enter the optimizer")
            if not trainer.round_has_signal:
                trainer.optimizer.zero_grad(set_to_none=True)
            self.before = [local_tensor(parameter).clone() for parameter, _ in self.factors.values()]

        def on_optimizer_step(self, args, state, control, **kwargs):
            self.changed = any(not torch.equal(value, local_tensor(parameter))
                               for value, (parameter, _) in zip(self.before, self.factors.values(), strict=True))
            self.before = []

        def on_step_end(self, args, state, control, **kwargs):
            trainer = self.trainer
            skipped = ("halo_breaker" if getattr(trainer, "_breaker_tripped_this_step", False) else
                       "accelerator_skip" if trainer.accelerator.optimizer_step_was_skipped else
                       "no_policy_gradient" if not trainer.round_has_signal else None)
            row = account(trainer.history, state.global_step, trainer.groups, self.changed,
                          skipped, trajectories=TRAJECTORIES)
            if batches is not None:
                row.update(planned_attempt=batches[state.global_step - 1]["attempt"],
                           completed_at_unix=time(), attempt_seconds=monotonic() - trainer.attempt_started)
            trainer.history.append(row)
            trainer.groups = []
            trainer.completed = row["completed"]
            append_update(output / "updates.jsonl", row)
            print("CAPTION_PRODUCTION_UPDATE " + json.dumps({key: val for key, val in row.items() if key != "groups"}),
                  flush=True)
            if row["disposition"] in {"insufficient_distinct_passages", "unexpected_weight_change"}:
                raise ValueError("The optimizer change violated its training journal")
            control.should_save = row["disposition"] == "completed" and trainer.completed % SAVE_INTERVAL == 0
            if trainer.completed >= TARGET_UPDATES:
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kwargs):
            trainer = self.trainer
            checkpoint = publish_checkpoint(Path(args.output_dir) / f"checkpoint-{state.global_step}",
                                            output, trainer.history, pins)
            if trainer.completed in {PAUSE_STEP, TARGET_UPDATES}:
                trainer.probe_step = trainer.completed
                trainer._sync_weights_to_engine_fenced(force=True)
                trainer.wait_at_checkpoint(checkpoint)
            return control

    class FitTrainer(environmental.DistributedAsyncEnvironmentalGRPOTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.history = verify_checkpoint(resume, pins)["history"] if resume is not None else []
            self.completed = self.history[-1]["completed"] if self.history else 0
            self.gate_passed = (output / "checkpoint-5-direction.json").is_file()
            self.groups = []
            self.round_has_signal = False
            self.probe_step = 0 if resume is None else PAUSE_STEP if self.completed == PAUSE_STEP and not self.gate_passed else None
            self.add_callback(Receipts(self))

        def _start_rollout_generation(self):
            result = super()._start_rollout_generation()
            if not (output / "live-0.json").is_file():
                raise ValueError("The stock baseline must be measured before optimizer work")
            if resume is not None and self.completed == PAUSE_STEP and not self.gate_passed:
                self.wait_at_checkpoint(resume)
            return result

        def _get_train_sampler(self, dataset=None):
            if batches is None:
                return super()._get_train_sampler(dataset)
            rows = len(self.train_dataset if dataset is None else dataset)
            repeats = self.args.steps_per_generation * self.num_iterations
            if (rows != len(batches) * MIN_PASSAGES or repeats != MIN_PASSAGES * TRAJECTORIES
                    or repeats != self.args.gradient_accumulation_steps or self.args.per_device_train_batch_size != 1
                    or self.num_generations != TRAJECTORIES or self.num_iterations != 1
                    or self.accelerator.num_processes != 1 or self._prefetch_enabled):
                raise ValueError("The pinned mixture requires one synchronous trainer and four draws per passage")
            return PlannedSampler(rows, repeats)

        def _sync_weights_to_engine_fenced(self, force=False):
            synced = super()._sync_weights_to_engine_fenced(force)
            if synced and self.probe_step is not None:
                write_protected(output / f"live-{self.probe_step}.json", measured_probe(8000, MODEL, probes))
                self.probe_step = None
            return synced

        def wait_at_checkpoint(self, checkpoint):
            if self.completed not in {PAUSE_STEP, TARGET_UPDATES}:
                raise ValueError("Unexpected serving milestone")
            expected = ready_for_comparison(output, self.completed, checkpoint / "production.json")
            ready = output / f"checkpoint-{self.completed}-probe-ready.json"
            pending = ready.with_suffix(".pending")
            write_protected(pending, expected)
            pending.rename(ready)
            if self.completed == PAUSE_STEP:
                self.gate_passed = wait_for_direction(output, expected)
                if not self.gate_passed:
                    raise NoDirectionalAgreement()

        def _collect_and_score_rollouts(self, inputs):
            self.sampled_fit_inputs = sampled_passages(inputs)
            if batches is not None and self.model.training:
                batch = batches[len(self.history)]
                require_planned_batch(self.sampled_fit_inputs, batch)
                admit_attempt(output, batch["attempt"], pins["schedule_sha256"])
                self.attempt_started = monotonic()
            return super()._collect_and_score_rollouts(inputs)

        def _populate_completion_logs(self, rollout_results, rewards, advantages, mode):
            if mode == "train":
                groups = summarize_groups([
                    (identity, result.counts_toward_baseline, result.total_reward)
                    for identity, result in zip(self.sampled_fit_inputs, rollout_results, strict=True)
                ], TRAJECTORIES)
                if batches is not None:
                    for i, group in enumerate(groups):
                        record_lookup_group(group, rollout_results[i * TRAJECTORIES:(i + 1) * TRAJECTORIES],
                                            incremental_environment.METRICS_KEY,
                                            incremental_environment.VERIFIED_LOOKUP_OUTCOMES_KEY)
                self.groups.extend(groups)
            return super()._populate_completion_logs(rollout_results, rewards, advantages, mode)

        def _track_zero_gradient_round(self, advantages, ratio, loss_mask, rollout_results):
            super()._track_zero_gradient_round(advantages, ratio, loss_mask, rollout_results)
            self.round_has_signal = self._zero_gradient_rounds == 0

    sys.argv = [sys.argv[0], str(config)]
    environmental.DistributedAsyncEnvironmentalGRPOTrainer = FitTrainer
    environmental.log_script_dataset_examples = lambda *args, **kwargs: None
    try:
        with_distributed_teardown(environmental.main)()
    except NoDirectionalAgreement:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return 0
