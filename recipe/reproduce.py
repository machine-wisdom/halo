"""Verify the frozen Naql-9B inputs or run the original fit worker in a local container."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import time

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker"
sys.path.insert(0, str(WORKER))

from training import qwen9b_grpo_fit as trainer
from training.fit_pool import load_mixture
from training.production_grpo import digest
from training.stock_grpo import CALIBRATION_EPISODES
from training.verify_v3_adapter import write_protected

PINS = json.loads((HERE / "pins.json").read_bytes())


def verify_inputs(frozen, balanced):
    for line in (HERE / "WORKER-SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(WORKER / name) != expected:
            raise ValueError(f"Modified worker source: {name}")
    if trainer.trainer_code_sha() != PINS["trainer_code_sha256"]:
        raise ValueError("The trainer overlays differ from the historical fit")
    experiment, sections, _ = trainer.fit_experiment(frozen, WORKER)
    if not set(CALIBRATION_EPISODES) <= {row["id"] for row in sections["training"]}:
        raise ValueError("The frozen a02 calibration cohort is incomplete")
    rows, schedule = load_mixture(balanced, PINS["pool_sha256"], PINS["schedule_sha256"])
    if len(rows) != PINS["training_rows"] or len(schedule["attempts"]) != PINS["attempt_limit"]:
        raise ValueError("The frozen balanced pool or schedule has the wrong size")
    return {
        "training_windows": len(rows),
        "scheduled_attempts": len(schedule["attempts"]),
        "a02_calibration_windows": len(CALIBRATION_EPISODES),
        "source_index_sha256": experiment["source_index_sha256"],
        "trainer_code_sha256": PINS["trainer_code_sha256"],
    }


class BindMountResults:
    """The local output directory is already the durable checkpoint location."""

    def commit(self):
        os.sync()


@contextmanager
def input_location(source, destination):
    source = source.resolve(strict=True)
    if source == destination.resolve():
        yield
        return
    destination.symlink_to(source, target_is_directory=True)
    try:
        yield
    finally:
        destination.unlink()


def run(output, run_id, minutes):
    if trainer.run_family(run_id) != "bg208-qwen9b-fit":
        raise ValueError("Use a fresh run ID beginning with bg208-qwen9b-fit-")
    if minutes <= 15:
        raise ValueError("The fit needs a time budget above 15 minutes")
    plan = {"run_id": run_id, "reviewed_commit": PINS["fit_commit"]}
    plan.update({key: PINS[key] for key in trainer.MIXTURE_PINS})
    trainer.ENTRY = str(WORKER / "training/qwen9b_grpo_fit.py")
    output = output / run_id
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    write_protected(output / "plan.json", plan)
    code, error, completed, attempts = 1, None, 0, []
    try:
        with TemporaryDirectory(prefix="naql-fit-") as scratch:
            code = trainer.run_fit(plan, BindMountResults(), output, Path(scratch), time() + minutes * 60)
        history = output / "updates.jsonl"
        if history.is_file():
            attempts = [json.loads(line) for line in history.read_text().splitlines()]
            completed = attempts[-1]["completed"] if attempts else 0
        if code == 0:
            suffix = f"checkpoint-{trainer.TARGET_UPDATES}"
            direction = json.loads((output / f"{suffix}-direction.json").read_bytes())
            run_pins = json.loads((output / "pins.json").read_bytes())
            checkpoint = output / suffix
            trainer.verify_checkpoint(checkpoint, run_pins, direction["checkpoint_sha256"])
            if (completed != trainer.TARGET_UPDATES or direction["agreed"] is not True
                    or run_pins["weight_sha256s"] != PINS["weight_sha256s"]
                    or digest(checkpoint / "adapter_model.safetensors") != direction["adapter_sha256"]):
                raise ValueError("The run did not produce the required checkpoint and serving receipt")
            print(json.dumps({"adapter": str(checkpoint / "adapter_model.safetensors"),
                              "adapter_sha256": direction["adapter_sha256"]}), flush=True)
        elif code == 2:
            error = "Checkpoint 5 failed the same-direction serving check"
        else:
            error = f"The fit worker exited with code {code}"
    except Exception as exc:
        code, error = 1, f"{type(exc).__name__}: {exc}"
    finally:
        history = output / "updates.jsonl"
        if history.is_file() and not attempts:
            attempts = [json.loads(line) for line in history.read_text().splitlines()]
            completed = attempts[-1]["completed"] if attempts else 0
        terminal = {"run_id": run_id, "exit_code": code, "error": error,
                    "optimizer_updates": completed, "attempts": len(attempts),
                    "dispositions": Counter(row["disposition"] for row in attempts)}
        write_protected(output / "terminal.json", terminal)
        print(json.dumps(terminal), flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("check", help="validate the exact fit inputs offline")
    check.add_argument("frozen", type=Path)
    check.add_argument("balanced", type=Path)
    fit = commands.add_parser("fit", help="run the fit inside the pinned Halo container")
    fit.add_argument("run_id")
    fit.add_argument("--frozen", type=Path, default=Path("/frozen"))
    fit.add_argument("--balanced", type=Path, default=Path("/balanced"))
    fit.add_argument("--output", type=Path, default=Path("/fit-results"))
    fit.add_argument("--minutes", type=int, default=220)
    args = parser.parse_args()
    if args.action == "check":
        print(json.dumps(verify_inputs(args.frozen, args.balanced), sort_keys=True))
        return 0
    os.umask(0o077)
    print(json.dumps(verify_inputs(args.frozen, args.balanced), sort_keys=True), flush=True)
    with input_location(args.frozen, Path("/frozen")), input_location(args.balanced, Path("/balanced")):
        return run(args.output.resolve(), args.run_id, args.minutes)


if __name__ == "__main__":
    raise SystemExit(main())
