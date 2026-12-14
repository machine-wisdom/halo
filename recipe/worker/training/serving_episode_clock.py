"""Advance the Halo episode by measured serving work, independent of actor wait."""

from contextlib import contextmanager
from math import isfinite
from time import monotonic


def predict(model, row):
    prefill, prefill_rate = model["prefill_offset_s_and_s_per_prompt_token"]
    decode, decode_rate = model["decode_offset_s_and_s_per_generated_token"]
    return (prefill + prefill_rate * row["prompt_tokens"] + decode + decode_rate * row["completion_tokens"]
            + model["serving_queue_median_s"] + model["client_overhead_median_s"])


class ServingEpisodeClock:
    def __init__(self, calibration, *, wall=monotonic):
        if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in (
            *calibration["prefill_offset_s_and_s_per_prompt_token"],
            *calibration["decode_offset_s_and_s_per_generated_token"],
            calibration["serving_queue_median_s"], calibration["client_overhead_median_s"],
        )):
            raise ValueError("A versioned serving calibration requires finite nonnegative coefficients")
        self.calibration = calibration
        self.wall = wall
        self.seconds = 0
        self.started = None

    def __call__(self):
        return self.seconds if self.started is None else self.seconds + self.wall() - self.started

    def receive(self, message):
        if message.prompt_token_ids is None or message.token_ids is None:
            raise ValueError("Serving clock requires recorded prompt and sampled output tokens")
        self.seconds += predict(self.calibration, {
            "prompt_tokens": len(message.prompt_token_ids), "completion_tokens": len(message.token_ids),
        })

    @contextmanager
    def local_work(self):
        self.started = self.wall()
        try:
            yield
        finally:
            self.seconds = self()
            self.started = None
