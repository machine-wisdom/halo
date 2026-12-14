"""Freeze inputs and configuration for the measured Halo v3 caption run."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from training.caption_episode_v3 import load_packet
from training.streaming_inputs import load_streaming_sections
from full_source_index import INDEX_NAME, MANIFEST_NAME


HALO_REVISION = "d18283633f241412d888c2d9a3c3858698be38bd"
STOCK_ROUTE = "stock-retrieval-grpo"
MODEL_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
INDEX_SHA256 = "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7"
PACKET_RECEIPT_SHA256 = "a46be685475a751de19a65dfe5cd03f7f01e1a6c344d679a454cc38894b75a4c"
MAX_STEPS = 12
TRUNCATION_STOP = 0.75
DROPPED_GROUP_CEILING = 0.5
SPREAD_FLOOR = 0.05
INITIAL_STD_FLOOR = 0.2
RECOVERY_STD_FLOOR = 0.1
RECOVERY_OBSERVATIONS = 2

SHARED_SETTINGS = {
    "max_turns": 6,
    "max_retries": 0,
    "episode_timeout": 180,
    "request_timeout": 40,
    "rollout_max_tokens": 768,
    "rollout_max_episode_tokens": 1536,
    "rollout_thinking": False,
}


def input_rows(packet):
    train, train_evidence = load_packet(packet / "train.jsonl")
    validation, validation_evidence = load_packet(packet / "validation.jsonl")
    if any(row["writer_receipt_sha256"] != PACKET_RECEIPT_SHA256 for row in (train_evidence, validation_evidence)):
        raise ValueError("Expected the exact approved #83 writer packet")
    families = [
        {row["provenance"]["family_id"] for row in rows} for rows in (train, validation)
    ]
    if families[0] & families[1] or (len(train), len(validation)) != (46, 8):
        raise ValueError("The episode counts or recording split differ from the freeze")
    for rows in (train, validation):
        for row in rows:
            arabic = row["arabic"].split()
            expected = "\n".join(f"{position} {word}" for position, word in enumerate(arabic))
            if row["prompt"] != expected or row["source_index_sha256"] != INDEX_SHA256 or not row["commentary"]:
                raise ValueError("An episode does not match the frozen policy input and reward context")
    return {"train": train, "test": validation}


def prepare(packet, bundle, destination, *, incremental=False, one_update=False):
    from datasets import Dataset, DatasetDict

    manifest = json.loads((bundle / MANIFEST_NAME).read_bytes())
    with (bundle / INDEX_NAME).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != INDEX_SHA256:
            raise ValueError("Source SQLite differs from the frozen Bridges index")
    if manifest.get("index_sha256") != INDEX_SHA256 or manifest.get("index_filename") != INDEX_NAME:
        raise ValueError("Source manifest does not match the approved index")
    key = os.environ.get("CAPTION_EXPANDED_CORPUS_SHA256")
    if key:
        from training.expanded_corpus import load_registration, native_fit_ids, require_fit_scale, verify_expanded_packet
        if not (one_update and incremental):
            raise ValueError("Use the native streaming recipe for an expanded corpus")
        require_fit_scale(load_registration(key), "grpo")
        fit_ids = native_fit_ids(verify_expanded_packet(packet, key)["training"])
    elif one_update:
        if not incremental:
            raise ValueError("The bounded native update requires the streaming environment")
        receipt = packet / "receipt.json"
        if hashlib.sha256(receipt.read_bytes()).hexdigest() != "e8d650ce7f730f02d3db6e3601dd3c270c521d2f3a5f09137b2bc72188fcb907":
            raise ValueError("Expected the approved #122 Nano episode receipt")
    if incremental:
        sections = load_streaming_sections(packet, INDEX_SHA256, expanded=bool(key))
        if key:
            sections["train"] = [row for row in sections["train"] if json.loads(row["record"])["id"] in fit_ids]
            if len(sections["train"]) != len(fit_ids):
                raise ValueError("Native dataset does not contain every eligible training episode")
    else:
        sections = {
            split: [
                {"prompt": row["prompt"], "record": json.dumps(row, ensure_ascii=False, sort_keys=True)}
                for row in rows
            ]
            for split, rows in input_rows(packet).items()
        }
    if one_update and not key and (len(sections["train"]), len(sections["test"])) != (36, 6):
        raise ValueError("Expected 36 assigned training and six validation episodes")
    datasets = DatasetDict({split: Dataset.from_list(rows) for split, rows in sections.items()})
    datasets.save_to_disk(str(destination))
    return {split: len(rows) for split, rows in datasets.items()}


def recipe(path, model, dataset, output, source, scorer, prompt, *, incremental=False, one_update=False,
           autoresearch=None, serving_clock=None, quotation_config=None, continuation_steps=None, continuation_lr=None,
           production_updates=None, resume_checkpoint=None, stock_experiment=None):
    import yaml

    values = yaml.safe_load(path.read_bytes())
    values.update(
        **SHARED_SETTINGS,
        model_name_or_path=str(model),
        environment_type="besmellm_caption_v3",
        environment_kwargs={
            "source_path": str(source),
            "source_sha256": INDEX_SHA256,
            "prompt_path": str(prompt),
            "scorer_dir": str(scorer),
            "tool_error_penalty": 0.0,
            "tool_success_reward": 0.0,
        },
        rewards=[{"source": "environment"}],
        dataset=[str(dataset)],
        test_size=None,
        context_fields=["record"],
        output_dir=str(output),
        rollout_connection_timeout=90,
        rollout_actor_budget=16,
        max_concurrent_rollouts=8,
        eval_rollout_batch_size=8,
        rollout_server_configs=[{"url": "http://127.0.0.1:8000", "group_port": 51216}],
        enable_prefetch=False,
        reasoning_floor=0.0,
        num_generations=8,
        gradient_accumulation_steps=16,
        packed_microbatch_tokens=2048,
        max_steps=MAX_STEPS,
        learning_rate=3e-6,
        lr_scheduler_type="constant",
        warmup_steps=0,
        scale_rewards="batch",
        scale_rewards_std_floor=INITIAL_STD_FLOOR,
        drop_degenerate_groups=True,
        early_stop_on_skipped_updates=True,
        early_stop_patience=2,
        eval_strategy="steps",
        eval_steps=4,
        eval_on_start=True,
        save_steps=1,
        save_total_limit=3,
        report_to=[],
        seed=20261208,
    )
    if incremental:
        values["environment_type"] = "besmellm_caption_incremental"
        values["environment_kwargs"].pop("prompt_path")
        values["max_turns"] = 256
    if quotation_config is not None:
        if not incremental:
            raise ValueError("Quotation settings require the incremental caption environment")
        values["environment_kwargs"]["quotation_config"] = json.loads(quotation_config.read_bytes())
    if one_update:
        if not incremental:
            raise ValueError("The bounded native update requires the streaming environment")
        values["environment_kwargs"]["audit_sampled_actions"] = True
        values.update(
            max_steps=1, gradient_accumulation_steps=8, eval_strategy="no",
            ray_address="127.0.0.1:6379",
            eval_on_start=False, log_completions=False, save_completions=False,
        )
    if autoresearch is not None:
        if not (incremental and one_update and autoresearch in {"high-lr-3e-5", "grpo-from-sft", STOCK_ROUTE} and serving_clock):
            raise ValueError("Expected a bounded autoresearch recipe with the frozen serving clock")
        values["environment_kwargs"]["serving_calibration"] = json.loads(serving_clock.read_bytes())
        values.update(learning_rate=3e-5 if autoresearch == "high-lr-3e-5" else 3e-6,
                      rollout_temperature=0.7, rollout_max_tokens=1024,
                      rollout_max_episode_tokens=4096, train_on_sampled_tokens=True)
    elif serving_clock:
        raise ValueError("Serving clock requires an explicit autoresearch recipe")
    if continuation_steps is not None or continuation_lr is not None:
        if (autoresearch not in ("grpo-from-sft", STOCK_ROUTE) or continuation_steps is None or continuation_steps < 1
                or continuation_lr is None or not math.isfinite(continuation_lr) or continuation_lr <= 0):
            raise ValueError("Expected a verified warm start, positive step count and positive finite learning rate")
        values.update(max_steps=continuation_steps, learning_rate=continuation_lr)
    if production_updates is not None:
        from training.production_grpo import validate_target

        validate_target(production_updates, continuation_steps, continuation_lr)
        if autoresearch not in ("grpo-from-sft", STOCK_ROUTE) or not one_update:
            raise ValueError("The production baseline requires the registered streaming continuation")
        values["environment_kwargs"]["audit_sampled_actions"] = False
        values.update(max_concurrent_rollouts=16, num_generations=4, gradient_accumulation_steps=16,
                      per_device_train_batch_size=1, steps_per_generation=16, num_iterations=1,
                      save_strategy="steps", save_steps=continuation_steps + 1,
                      save_only_model=False, logging_steps=1, ignore_data_skip=False)
        if resume_checkpoint is not None:
            values["resume_from_checkpoint"] = str(resume_checkpoint)
    elif resume_checkpoint is not None:
        raise ValueError("Resumable milestones require the production baseline")
    if autoresearch == STOCK_ROUTE:
        if stock_experiment is None or quotation_config is None:
            raise ValueError("Stock route requires the frozen experiment and shipped caption binder")
        from training.stock_grpo import read_experiment

        exp = read_experiment(stock_experiment, os.environ["CAPTION_STOCK_EXPERIMENT_SHA256"])
        values["environment_kwargs"]["stock_experiment"] = exp
        generations = exp["trajectories_per_passage"]
        batch = 4 * generations  # Two optimizer ranks, eight distinct passages globally.
        values.update(num_generations=generations, gradient_accumulation_steps=batch,
                      steps_per_generation=batch, rollout_temperature=0.7, use_peft=True, text_only_model=False,
                      lora_r=64, lora_alpha=128, lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    elif stock_experiment is not None:
        raise ValueError("Stock experiment requires the named stock route")
    for field in ("early_stop_entropy_band", "early_stop_logratio_gap", "reasoning_price_cap", "rollout_max_answer_tokens"):
        values.pop(field, None)
    return values


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare")
    for name in ("packet", "bundle", "destination"):
        data.add_argument(name, type=Path)
    config = commands.add_parser("configure")
    for name in ("path", "model", "dataset", "output", "source", "scorer", "prompt"):
        config.add_argument(name, type=Path)
    data.add_argument("--incremental", action="store_true")
    config.add_argument("--incremental", action="store_true")
    config.add_argument("--autoresearch", choices=("high-lr-3e-5", "grpo-from-sft", "stock-retrieval-grpo"))
    config.add_argument("--stock-experiment", type=Path)
    config.add_argument("--serving-clock", type=Path)
    config.add_argument("--continuation-steps", type=int)
    config.add_argument("--continuation-lr", type=float)
    config.add_argument("--production-updates", type=int)
    config.add_argument("--resume-checkpoint", type=Path)
    config.add_argument("--quotation-config", type=Path)
    for subcommand in (data, config):
        subcommand.add_argument("--one-update", action="store_true")
    arguments = vars(parser.parse_args())
    command = arguments.pop("command")
    if command == "prepare":
        print(json.dumps(prepare(**arguments), sort_keys=True))
    else:
        print(yaml.safe_dump(recipe(**arguments), sort_keys=False), end="")


if __name__ == "__main__":
    main()
