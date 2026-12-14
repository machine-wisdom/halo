"""Preflight and serving verification for a receipt-bound native streaming update."""

import argparse
from collections import Counter
from dataclasses import fields
from hashlib import sha256
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError

import yaml

from full_source_index import open_full_index
from incremental_caption import action_tools
from passage_run import request
from training.streaming_inputs import timed_episode
from training.verify_v3_adapter import (
    ADAPTER_ALIAS, CheckpointError, REQUEST_SETTINGS, STOCK_ALIAS, encoded_json, fresh_engine, protected_output,
    verify_checkpoint, verify_local_base, vllm_version, write_protected,
)


def config_data(path):
    values = yaml.safe_load(path.read_bytes())
    if values["environment_type"] != "besmellm_caption_incremental" or values["max_steps"] < 1:
        raise ValueError("Expected a positive step target on the native incremental caption environment")
    return values


def dataset_counts():
    if plan := os.environ.get("CAPTION_STOCK_PLAN"):
        from training.stock_grpo import pool_receipt, read_experiment

        settings = json.loads(Path(plan).read_bytes())
        exp = read_experiment(Path(os.environ["CAPTION_STOCK_EXPERIMENT"]), settings["experiment_sha256"])
        receipt = pool_receipt(Path(os.environ["CAPTION_V3_DATA_MOUNT"]), exp)
        return [sum(receipt["counts"][split].values()) for split in ("training", "validation")]
    from training.expanded_corpus import load_registration

    key = os.environ.get("CAPTION_EXPANDED_CORPUS_SHA256")
    if not key:
        return [36, 6]
    registration = load_registration(key)
    return [registration["native_train_rows"],
            sum(row["episodes"] for row in registration["by_source"]["validation"].values())]


def fixed_record(values):
    from datasets import load_from_disk

    data = load_from_disk(values["dataset"][0])
    if [len(data["train"]), len(data["test"])] != dataset_counts():
        raise ValueError("Expected the frozen Nano development split")
    return timed_episode(data["test"][0]["record"], data["test"][0]["prompt"])


def preflight(path, local_cpu=False):
    from halo.environments.registry import build_environment
    from training.incremental_environment import CAPTURE_KEY  # registers the environment

    values = config_data(path)

    def parse(config_type):
        return config_type(**{field.name: values[field.name] for field in fields(config_type) if field.name in values})

    if local_cpu:
        settings = {**values["environment_kwargs"], "reward_terms": values["rewards"],
                    "max_turns": values["max_turns"]}
    else:
        from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig

        parse(AsyncRolloutConfig)
        settings = parse(EnvironmentConfig).to_env_config()
    environment = build_environment(values["environment_type"], settings)
    record, updates, _ = fixed_record(values)
    if experiment := values["environment_kwargs"].get("stock_experiment"):
        from training.production_grpo import system_prompt_sha256
        from training.stock_runtime import segment_clock

        segments = segment_clock(record)
        expected = system_prompt_sha256(experiment["system_prompt"])
    else:
        expected = os.environ.get("CAPTION_SYSTEM_PROMPT_SHA256")
    ids, (step,) = environment.reset([record["prompt"]], [{"record": record}])
    try:
        messages = step.observation
        first = messages[-1]["content"]
        empty = bool(experiment and segments[0]["word_end"] == 0)
        prefix = first.split("New word IDs:\n", 1)[1].split("\nListener captions:", 1)[0]
        panel_digest = None
        if expected:
            from training.production_checkpoint import panel
            from training.production_grpo import validate_attempt_position

            if sha256(messages[0]["content"].encode()).hexdigest() != expected:
                raise ValueError("Rendered GRPO system prompt differs from the frozen policy prompt")
            validate_attempt_position(values["max_steps"], dataset_counts()[0])
            panel_digest = sha256(encoded_json([row["id"] for row, _, _ in panel(values)])).hexdigest()
        marked = values["environment_kwargs"].get("quotation_config") is not None
        if marked != ("Automatic quotation marks (both IDs included)" in first):
            raise ValueError("Native preflight did not use the configured quotation interaction")
        from training.streaming_inputs import numbered

        if prefix != ("" if empty else numbered(updates[0][2])):
            raise ValueError("Model-visible first request differs from the first timed Nano prefix")
        for _ in (segments if experiment else updates):
            # Synthetic metadata exercises the calibrated clock at preflight.
            # The real optimizer takes these IDs directly from the engine.
            (step,) = environment.step(ids, ["WAIT"], [{"prompt_token_ids": [1], "token_ids": [1]}])
        if not step.done or step.trajectory.episode_invalid:
            raise ValueError("Registered environment did not score a full waiting control")
        capture = step.trajectory.info[CAPTURE_KEY]
        return {
            "dataset_counts": dataset_counts(), "first_prefix_words": 0 if empty else len(updates[0][2]),
            "first_prefix_sha256": sha256(prefix.encode()).hexdigest(),
            "first_word_ready_ms": updates[0][1], "first_prefix_block": updates[0][0],
            "environment": values["environment_type"], "max_steps": values["max_steps"],
            "system_prompt_sha256": sha256(messages[0]["content"].encode()).hexdigest(), "marked_review": marked,
            "tools_sha256": sha256(encoded_json(action_tools())).hexdigest(),
            **({"checkpoint_panel_sha256": panel_digest} if panel_digest else {}),
            "waiting_control_reward": step.trajectory.total_reward,
            "waiting_control_releases": len(capture["events"]),
            **({key: experiment[key] for key in ("sweep_window_segments", "sweep_stride_segments", "policy_max_wait_segments")}
               if experiment else {}),
        }
    finally:
        environment.cleanup(ids)


def initial_b_receipt(model, output, rank):
    import torch

    norms = []
    for name, parameter in model.named_parameters():
        if "lora_B" not in name:
            continue
        local = parameter.detach()
        if hasattr(local, "to_local"):
            local = local.to_local()
        if local.numel():
            norms.append(local.float().norm())
    maximum = float(torch.stack(norms).max()) if norms else 0.0
    if not math.isfinite(maximum):
        raise ValueError("Nonfinite initial adapter factor norm")
    receipt = {
        "local_b_factors": len(norms), "max_initial_b_norm": maximum,
    }
    write_protected(output / f"initial-b-rank-{rank}.json", receipt)
    return receipt


def record_native_batch(output, rank, rollouts, rewards, advantages, batch=1):
    from training.incremental_environment import CAPTURE_KEY, METRICS_KEY, SAMPLED_KEY

    rows = []
    for result, reward, advantage in zip(rollouts, rewards.tolist(), advantages.tolist(), strict=True):
        trajectory = result.trajectory
        info = trajectory.info if trajectory is not None else {}
        sampled = info.get(SAMPLED_KEY, {})
        rows.append({
            "rollout_batch": batch,
            "episode_id": sampled.get("episode_id"),
            "first_prefix": result.prompt,
            "sampled_actions": sampled.get("answers", []),
            "capture": info.get(CAPTURE_KEY),
            "scorer": info.get(METRICS_KEY),
            "environment_scalar": result.total_reward,
            "native_reward": reward,
            "native_advantage_after_breaker": advantage,
            "valid": bool(trajectory and not result.error and not trajectory.episode_invalid),
        })
    suffix = "" if batch == 1 else f"-batch-{batch}"
    write_protected(output / f"native-rank-{rank}{suffix}.json", rows)


def fixed_inference(port, alias, values, single_token=False, episode=None):
    from training.incremental_environment import TimedCaptionRollout

    record, updates, end = episode if episode is not None else fixed_record(values)
    settings = values["environment_kwargs"]
    index = open_full_index(Path(settings["source_path"]), settings["source_sha256"])
    experiment = settings.get("stock_experiment")
    if experiment is not None:
        from training.stock_runtime import stock_driver

        engine = stock_driver(record, index, settings["quotation_config"], experiment)
    else:
        engine = TimedCaptionRollout(index, updates, end, monotonic, decode_schedule=record["decode_schedule"],
                                     quotation_config=settings.get("quotation_config"))
    engine.advance()
    session = engine.session
    decisions = []
    while session.active:
        messages = session.request()
        options = ({"max_tokens": 1, "logprobs": True, "top_logprobs": 20} if single_token else {})
        payload = {
            **REQUEST_SETTINGS, "max_tokens": 384, **options, "model": alias, "messages": messages,
            "tools": action_tools(), "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        start = monotonic()
        response = request(port, payload)
        if response.get("model") != alias:
            raise ValueError("Fixed prefix response identified the wrong policy")
        choice, = response["choices"]
        if single_token:
            tokens = (choice.get("logprobs") or {}).get("content") or ()
            if len(tokens) != 1 or not tokens[0].get("top_logprobs"):
                raise ValueError("First sampled token has no comparable content log-probabilities")
            rows = tokens[0]["top_logprobs"]
            if episode is not None and any(not row["token"].startswith("token_id:") for row in rows):
                raise ValueError("Production serving comparison requires token IDs from both engines")
            return {
                tuple(row["token"].encode() if episode is not None else
                      row.get("bytes") or row["token"].encode()): row["logprob"]
                for row in rows if math.isfinite(row["logprob"])
            }
        if episode is not None:
            message = choice["message"]
            decisions.append({
                "finish_reason": choice["finish_reason"], "content": message.get("content"),
                "tools": [call["function"] for call in message.get("tool_calls") or ()],
            })
        message = choice["message"] if choice["finish_reason"] not in ("length", "abort") else None
        if experiment is not None:
            engine.accept(message, duration_ms=(monotonic() - start) * 1000)
        else:
            session.accept(message)
        if not session.active:
            engine.advance()
    capture = session.capture()
    if episode is not None:
        capture["decisions"] = decisions
    return capture


def speaker_captions(capture):
    return [
        {field: event.get(field) for field in ("kind", "start", "end", "status", "source_id", "arabic", "heard_arabic", "english")}
        for event in capture["events"]
    ]


def probe_comparison(left, right):
    if not left or not right:
        return {"available": False, "common_top_tokens": 0}
    comparable = left.keys() & right.keys()
    return {
        "available": bool(comparable),
        "common_top_tokens": len(comparable),
        "max_common_logprob_delta_nats": max((abs(left[key] - right[key]) for key in comparable), default=None),
        "top_token_changed": max(left, key=left.get) != max(right, key=right.get),
    }


def probe_model(port, model, values, episode=None):
    transport = None
    try:
        capture, capture_error = fixed_inference(port, model, values, episode=episode), None
    except HTTPError as error:
        capture, capture_error = None, type(error).__name__
        try:
            with error:
                body = error.read(4096).lower()
        except (OSError, HTTPException, ValueError):
            body = b""
        reason = "other"
        if b"context length" in body or b"max_model_len" in body:
            reason = "context_length"
        elif b"tool" in body and b"argument" in body:
            reason = "tool_arguments"
        transport = {"status": error.code, "reason": reason}
    except (OSError, ValueError, KeyError, TypeError) as error:
        capture, capture_error = None, type(error).__name__
    try:
        scores, score_error = fixed_inference(port, model, values, single_token=True, episode=episode), None
    except (OSError, ValueError, KeyError, TypeError) as error:
        scores, score_error = {}, type(error).__name__
    return {
        "capture": capture,
        "capture_error": capture_error,
        **({"capture_http_error": transport} if transport else {}),
        "scores": [[list(key), score] for key, score in scores.items()],
        "score_error": score_error,
    }


def run_live_probe(values, model, output, step, *, production=False):
    if production:
        from training.production_checkpoint import panel, probe_panel, verify_step_zero

        probes = probe_panel(8000, model, values, panel(values), probe_model)
    else:
        probes = probe_model(8000, model, values)
    write_protected(output / f"live-{step}.json", probes)
    if production and step == 0 and not (os.environ.get("CAPTION_RESUME_CHECKPOINT") or os.environ.get("CAPTION_STOCK_PLAN")):
        verify_step_zero(output, probes)


def compare_probes(left, right):
    left_scores, right_scores = ({tuple(key): score for key, score in row["scores"]} for row in (left, right))
    left_captions, right_captions = (row["capture"] for row in (left, right))
    return {
        **probe_comparison(left_scores, right_scores),
        "score_errors": [left["score_error"], right["score_error"]],
        "capture_errors": [left["capture_error"], right["capture_error"]],
        "captions_equal": (speaker_captions(left_captions) == speaker_captions(right_captions)
                           if left_captions is not None and right_captions is not None else None),
    }


def final_checkpoint_step(updates, planned_steps):
    if (planned_steps < 1 or len(updates) != planned_steps
            or any(update["step"] != step for step, update in enumerate(updates, start=1))):
        raise ValueError("Incomplete optimizer step receipts for the planned training run")
    if not all(update["completed"] for update in updates):
        raise ValueError("At least one planned step has no verified optimizer update")
    return planned_steps


def production_progress(checkpoint_root, trainer_code):
    from training.production_grpo import SAVE_INTERVAL, TRAJECTORIES, run_pins, verify_resume

    target = int(os.environ["CAPTION_PRODUCTION_UPDATES"])
    stop_at = int(os.environ["CAPTION_PRODUCTION_STOP_AT"])
    pins = run_pins()
    trajectories = pins.get("trajectories_per_passage", TRAJECTORIES)
    history = []
    if resume := os.environ.get("CAPTION_RESUME_CHECKPOINT"):
        history = verify_resume(Path(resume), pins)["history"]
    resumed_at = history[-1]["completed"] if history else 0
    journal = checkpoint_root / "updates.jsonl"
    if journal.exists():
        # A timed-out worker may leave one partial append. Only count complete lines.
        text = journal.read_text()
        history.extend(json.loads(line) for line in text[:text.rfind("\n") + 1].splitlines())
    completed = history[-1]["completed"] if history else 0
    keep = []
    missing = []
    for step in range(resumed_at + SAVE_INTERVAL, completed + 1, SAVE_INTERVAL):
        path = checkpoint_root / f"checkpoint-{step}"
        try:
            verify_resume(path, pins)
            keep.append(step)
        except (OSError, ValueError, KeyError):
            missing.append(step)
    outcome = ("time_budget_reached" if trainer_code == 124 else "trainer_failed" if trainer_code
               else "checkpoint_missing" if missing else
               "degenerate_group_review" if history and history[-1]["inspect_ties"] else
               "serving_review_pending" if completed == stop_at else "early_stop_or_attempt_limit")
    dispositions = Counter(row["disposition"] for row in history)
    groups = [group for row in history for group in row["groups"]]
    by_source = {}
    for group in groups:
        if group["passage"]:
            episode, source, family = group["passage"]
            bucket = by_source.setdefault(source, {"episodes": set(), "families": set()})
            bucket["episodes"].add(episode)
            if family:
                bucket["families"].add(family)
    write_protected(checkpoint_root / "optimizer-progress.json", {
        "outcome": outcome, "trainer_exit_code": trainer_code, "planned_completed_updates": target,
        "completed_updates": completed, "attempts": len(history), "dispositions": dispositions,
        "resumed_at": resumed_at, "verified_milestones": keep, "missing_milestones": missing,
        "scheduled_trajectories": trajectories * len(groups), "valid_trajectories": sum(group["valid"] for group in groups),
        "incomplete_groups": sum(group["valid"] < trajectories for group in groups),
        "degenerate_group_rate": sum(group["degenerate"] for group in groups) / len(groups) if groups else None,
        "coverage": {src: {key: len(value) for key, value in bucket.items()} for src, bucket in by_source.items()},
    })
    return outcome


def record_progress(config, checkpoint_root, trainer_code):
    if os.environ.get("CAPTION_PRODUCTION_UPDATES"):
        return production_progress(checkpoint_root, trainer_code)
    planned = config_data(config)["max_steps"]
    journal = checkpoint_root / "updates.jsonl"
    updates = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    completed = [row["step"] for row in updates if row["completed"]]
    latest = None
    rejected = []
    for step in reversed(completed):
        try:
            latest = verify_checkpoint(checkpoint_root, step)
            break
        except CheckpointError as error:
            rejected.append({"step": step, "reason": str(error)})
    if trainer_code == 124:
        outcome = "time_budget_reached"
    elif trainer_code:
        outcome = "trainer_failed"
    else:
        try:
            final = final_checkpoint_step(updates, planned)
        except ValueError:
            outcome = "early_stop_or_skipped_updates"
        else:
            outcome = "complete" if latest and latest["step"] == final else "checkpoint_missing"
    write_protected(checkpoint_root / "optimizer-progress.json", {
        "outcome": outcome, "trainer_exit_code": trainer_code, "planned_steps": planned,
        "recorded_steps": len(updates), "completed_steps": completed,
        "latest_verified_checkpoint": latest, "rejected_checkpoints": rejected,
    })
    return outcome


def reload(config, checkpoint_root, model, template, executable):
    values = config_data(config)
    if os.environ.get("CAPTION_PRODUCTION_UPDATES"):
        from training.production_checkpoint import reload_milestone

        parent = Path(path) if (path := os.environ.get("CAPTION_WARM_ADAPTER")) else None
        starting = Path(path) if (path := os.environ.get("CAPTION_RESUME_CHECKPOINT")) else parent
        return reload_milestone(values, checkpoint_root, config, model, template, executable, probe_model,
                                parent=parent, starting=starting, destination=checkpoint_root,
                                tool_examples=os.environ.get("CAPTION_TOOL_EXAMPLES"))
    updates = [json.loads(line) for line in (checkpoint_root / "updates.jsonl").read_text().splitlines()]
    final_step = final_checkpoint_step(updates, values["max_steps"])
    adapter = verify_checkpoint(checkpoint_root, final_step)
    initial_norms = [json.loads(path.read_bytes()) for path in sorted(checkpoint_root.glob("initial-b-rank-*.json"))]
    if len(initial_norms) != 2 or not sum(row["local_b_factors"] for row in initial_norms):
        raise ValueError("Expected initial trainable LoRA B measurements from both ranks")
    warm = os.environ.get("CAPTION_WARM_ADAPTER")
    if warm is None and any(row["max_initial_b_norm"] != 0 for row in initial_norms):
        raise ValueError("A nonzero initialization requires a direct tensor delta comparison")
    if warm is not None:
        from training.autoresearch_movement import effective_norm

        if not all(row["max_initial_b_norm"] > 0 for row in initial_norms):
            raise ValueError("The warm adapter did not initialize all trainer ranks")
        movement = effective_norm(checkpoint_root / adapter["directory"],
                                  Path(os.environ.get("CAPTION_TRAINER_WARM_ADAPTER", warm)))
        if not math.isfinite(movement) or movement <= 1e-8:
            raise ValueError("The warm-start optimizer did not move the policy")
    verify_local_base(model)
    output = protected_output(checkpoint_root / "streaming-reload")
    result = {
        "adapter": adapter, "vllm_version": vllm_version(executable), "arms": {},
        "initial_b_rank_norms": initial_norms,
        "max_lora_b_l2_delta_from_zero": adapter["maximum_b_norm"],
        **({"effective_lora_l2_delta_from_warm_start": movement} if warm is not None else {}),
    }
    probes = {}
    with fresh_engine(executable, model, checkpoint_root / adapter["directory"], template, output) as port:
        for alias in (STOCK_ALIAS, ADAPTER_ALIAS):
            probes[alias] = probe_model(port, alias, values)
            capture = probes[alias]["capture"]
            result["arms"][alias] = {
                "probe_sha256": write_protected(output / f"{alias}.json", probes[alias]),
                "capture_error": probes[alias]["capture_error"],
                "release_statuses": dict(Counter(row["status"] for row in capture["events"])) if capture else None,
                "tool_receipts": len(capture["receipts"]) if capture else None,
            }
    live = json.loads((checkpoint_root / f"live-{final_step}.json").read_bytes())
    initial = json.loads((checkpoint_root / "live-0.json").read_bytes())
    result["reloaded_adapter_vs_stock"] = compare_probes(probes[STOCK_ALIAS], probes[ADAPTER_ALIAS])
    result["live_updated_vs_reloaded"] = compare_probes(live, probes[ADAPTER_ALIAS])
    result["live_initial_vs_updated"] = compare_probes(initial, live)
    write_protected(output / "aggregate.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rehearsal = commands.add_parser("preflight")
    rehearsal.add_argument("config", type=Path)
    rehearsal.add_argument("--local-cpu", action="store_true")
    check = commands.add_parser("reload")
    for name in ("config", "checkpoint_root", "model", "template"):
        check.add_argument(name, type=Path)
    check.add_argument("executable")
    for label in ("fresh-step-zero", "prepare-review", "retry-reload"):
        action = commands.add_parser(label)
        for name in ("config", "checkpoint_root", "template"):
            action.add_argument(name, type=Path)
        if label != "prepare-review":
            action.add_argument("model", type=Path)
            action.add_argument("executable")
        if label == "retry-reload":
            for name in ("dataset", "source", "worker-archive", "out"):
                action.add_argument("--" + name, type=Path, required=True)
            for name in ("parent", "starting"):
                action.add_argument("--" + name, type=Path)
            action.add_argument("--tool-examples", type=Path)
    status = commands.add_parser("progress")
    status.add_argument("config", type=Path)
    status.add_argument("checkpoint_root", type=Path)
    status.add_argument("trainer_code", type=int)
    options = vars(parser.parse_args())
    command = options.pop("command")
    if command == "progress":
        print(record_progress(**options))
        return
    if command in {"fresh-step-zero", "prepare-review", "retry-reload"}:
        from training.production_checkpoint import capture_parent_before_fit, prepare_review_evidence, reload_milestone

        values = config_data(options["config"])
        root, config, template = (options[key] for key in ("checkpoint_root", "config", "template"))
        if command == "fresh-step-zero":
            capture_parent_before_fit(values, root, options["model"], template, options["executable"], probe_model)
        elif command == "prepare-review":
            prepare_review_evidence(values, root, config, template)
        else:
            from training.production_grpo import digest

            evidence = json.loads((root / "serving-evidence.json").read_bytes())
            pins = evidence["pins"]
            if pins.get("route") == "stock-retrieval-grpo":
                if options["parent"] is not None or bool(options["starting"]) != ("starting_sha256" in evidence):
                    raise ValueError("Retry stock serving with the checkpoint's recorded starting policy")
                worker_sha = pins["worker_sha256"]
            else:
                if options["parent"] is None or options["starting"] is None:
                    raise ValueError("Retry warm-start serving with its original parent and starting adapter")
                worker_sha = pins["CAPTION_V3_CODE_SHA256"]
            if digest(options["worker_archive"]) != worker_sha:
                raise ValueError("Reload retry requires the original milestone worker archive")
            values["dataset"] = [str(options["dataset"])]
            values["environment_kwargs"]["source_path"] = str(options["source"])
            out = protected_output(options["out"])
            result = reload_milestone(values, root, config, options["model"], template, options["executable"],
                                      probe_model, parent=options["parent"], starting=options["starting"],
                                      destination=out, tool_examples=options["tool_examples"])
            print(json.dumps(result, sort_keys=True))
        return
    result = reload(**options) if command == "reload" else preflight(options["config"], local_cpu=options["local_cpu"])
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
