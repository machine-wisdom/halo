"""Write rank-zero update evidence and bound recovery from weak reward groups."""

import json
import math
from pathlib import Path

from training.v3_recipe import (
    DROPPED_GROUP_CEILING,
    RECOVERY_OBSERVATIONS,
    RECOVERY_STD_FLOOR,
    SPREAD_FLOOR,
    TRUNCATION_STOP,
)


def finite_metric(metrics, name):
    value = metrics.get(name)
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


class UpdateMonitor:
    def __init__(self):
        self.adjusted_at = None
        self.stable_steps = set()

    def step(self, step, logs):
        truncation = finite_metric(logs, "episode/truncation_rate")
        spread = finite_metric(logs, "reward/within_group_std")
        dropped = finite_metric(logs, "sampling/degenerate_group_frac")
        skipped = finite_metric(logs, "sampling/update_skipped")
        grad = finite_metric(logs, "grad_norm")
        action = "continue"
        unhealthy = spread is not None and dropped is not None and (
            spread <= SPREAD_FLOOR or dropped > DROPPED_GROUP_CEILING
        )
        if truncation is not None and truncation >= TRUNCATION_STOP:
            action = "stop_truncation"
        elif None in (truncation, dropped, skipped, grad):
            action = "stop_missing_update_metrics"
        elif spread is None and dropped < 1.0:
            action = "stop_missing_update_metrics"
        elif unhealthy or spread is None:
            if self.adjusted_at is None:
                self.adjusted_at = step
                action = "adjust_batch_std_floor"
            elif step >= self.adjusted_at + RECOVERY_OBSERVATIONS:
                action = "stop_unrecovered_reward_groups"
        completed = skipped == 0.0 and grad is not None and grad > 0
        stable = completed and action == "continue" and not unhealthy and spread is not None
        if stable:
            self.stable_steps.add(step)
        metrics = {
            key: value for key in logs
            if (key in ("loss", "grad_norm", "learning_rate") or key.startswith(("episode/", "reward", "sampling/")))
            and (value := finite_metric(logs, key)) is not None
        }
        return {
            "step": step, "completed": completed, "stable": stable, "truncation_rate": truncation,
            "within_group_reward_std": spread, "dropped_group_fraction": dropped, "action": action,
            "next_batch_std_floor": RECOVERY_STD_FLOOR if self.adjusted_at is not None else None,
            "metrics": metrics,
        }


def append_update(path: Path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
