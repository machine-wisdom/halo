"""Run two stock Arabic ASR models through one pinned offline caption route."""

import argparse
from hashlib import sha256
import json
import re
from pathlib import Path
import time
import wave

from full_source_index import open_full_index
from rolling_caption import AudioBlock

RATE = 16_000
BLOCK_MS = 7000
OVERLAP_MS = 750
INDEX_SHA256 = "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7"
DAR_SHA256 = "77f2082f2eaf7b7fd101466d46d1d9dc05302515bcc1063cd7a72f03c1a95104"
SAT_SHA256 = "572652c3b1c6a41ff99f87a206b65288500abe410f726c4890b04b19413d5489"
QWEN_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
RECOGNIZERS = {
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"),
    "2b": ("CohereLabs/cohere-transcribe-2.0", "48365bd792a8542f8a833ee468c261106a9dc80d"),
}


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def load_audio(path, expected_sha256, *, format):
    raw = path.read_bytes()
    if digest(raw) != expected_sha256:
        raise ValueError("Development audio digest changed")
    if format == "f32le":
        if len(raw) != RATE * 4 * 30:
            raise ValueError("Unexpected DAR float PCM size")
        return raw
    import numpy as np

    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, RATE, 2):
            raise ValueError("Expected mono 16 kHz signed-16-bit development WAV")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return (samples.astype("<f4") / 32768).tobytes()


def make_schedule(audio, source_origin_ms):
    frames, remainder = divmod(len(audio), 4)
    if not frames or remainder:
        raise ValueError("Invalid float32 audio frame alignment")
    duration_ms = (frames * 1000 + RATE - 1) // RATE
    plan = []
    left = 0
    for right in range(BLOCK_MS, duration_ms + BLOCK_MS, BLOCK_MS):
        end_ms = min(right, duration_ms)
        start_frame = left * RATE // 1000
        end_frame = min(frames, end_ms * RATE // 1000)
        plan.append((end_ms, AudioBlock(
            len(plan), source_origin_ms + left, source_origin_ms + end_ms,
            audio[start_frame * 4:end_frame * 4], speech_boundary=end_ms == duration_ms,
        )))
        if end_ms == duration_ms:
            break
        left = end_ms - OVERLAP_MS
    finish_ms = source_origin_ms + duration_ms
    plan.append((duration_ms, AudioBlock(len(plan), finish_ms, finish_ms, b"", end_of_stream=True)))
    return plan


def schedule_receipt(schedule):
    return [{
        "sequence": block.sequence, "start_ms": block.start_ms, "end_ms": block.end_ms,
        "arrival_ms": arrival, "audio_sha256": digest(block.audio), "end_of_stream": block.end_of_stream,
        "speech_boundary": block.speech_boundary,
    } for arrival, block in schedule]


def write_record(directory, name, value):
    raw = encode(value)
    with (directory / name).open("xb") as stream:
        stream.write(raw)
    return digest(raw)


def main():
    from importlib.metadata import version

    import torch
    from matched_dar_runtime import QwenTranslator, make_stock_decoder, replay

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("dar", "sat", "index", "nano", "2b", "output", "template"):
        cli.add_argument(f"--{name}", type=Path, required=True, dest=f"path_{name}")
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--check-load", action="store_true")
    cli.add_argument("--historical", action="store_true", help="Use the original matched-study controller.")
    args = cli.parse_args()
    if version("vllm") != "0.32.0" or version("transformers") != "5.27.0":
        raise ValueError("Unexpected vLLM or Transformers runtime")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    sources = open_full_index(args.path_index, INDEX_SHA256)
    translators = QwenTranslator(args.port, historical=args.historical)
    decoders = {
        name: make_stock_decoder(getattr(args, f"path_{name}"), name)
        for name in RECOGNIZERS
    }
    if args.check_load:
        for name, decoder in decoders.items():
            decoder.warmup()
            print(f"MATCHED_CPU_CHECKED {name}", flush=True)
        return
    config = {
        "cpu_threads": 4, "cpu_interop_threads": 1, "cpu_dtype": "float32", "sample_rate": RATE,
        "transformers": version("transformers"), "torch": version("torch"), "vllm": version("vllm"),
        "qwen": "Qwen/Qwen3.6-35B-A3B", "qwen_revision": QWEN_REVISION,
        "qwen_dtype": "bfloat16", "qwen_reasoning": "none", "qwen_temperature": 0,
        "qwen_template_sha256": digest(args.path_template.read_bytes()), "source_index_sha256": INDEX_SHA256,
        "block_ms": BLOCK_MS, "overlap_ms": OVERLAP_MS, "playback_rate": 1, "release_kind": "binder_commit",
        "device_allocation": "one H200 job, shared GPU server and matched CPU threads",
    }
    if not args.historical:
        config["caption_session"] = "incremental"
    options = [
        ("dar-dev-1", args.path_dar, DAR_SHA256, "f32le", 720_000, ("nano", "2b")),
        ("sat-publisher-dev-19", args.path_sat, SAT_SHA256, "wav", 0, ("2b", "nano")),
    ]
    result_files = {}
    for passage_id, path, audio_sha, format, source_start, order in options:
        pcm = load_audio(path, audio_sha, format=format)
        schedule = make_schedule(pcm, source_start)
        print(f"MATCHED_REPLAY_READY {passage_id} {len(schedule) - 1} blocks", flush=True)
        for name in order:
            decoder = decoders[name]
            decoder.warmup()
            origin = time.monotonic()
            trace = replay(sources, schedule, decoder, translators, source_origin_ms=source_start,
                           monotonic_origin=origin, historical=args.historical)
            artifact = {
                "recognizer": name, "recognizer_model": RECOGNIZERS[name][0],
                "recognizer_revision": RECOGNIZERS[name][1], "passage_id": passage_id,
                "audio_sha256": audio_sha, "pcm_sha256": digest(pcm), "audio_frames": len(pcm) // 4,
                "schedule": schedule_receipt(schedule),
                "config": config, "temperature": "warm", "clock_kind": "1x_monotonic",
                "input_start_s": origin, "release_kind": "binder_commit", "trace": trace,
            }
            filename = f"{passage_id}-{name}.json"
            result_files[filename] = write_record(args.path_output, filename, artifact)
            print(f"MATCHED_ARM_CAPTURED {passage_id} {name}", flush=True)
    receipt = {"config": config, "clips": len(options), "arms": len(result_files),
               "artifact_sha256": result_files}
    receipt_sha = write_record(args.path_output, "receipt.json", receipt)
    print(f"MATCHED_REPLAY_RECEIPT {receipt_sha}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as error:
        if isinstance(error.name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.]{0,100}", error.name):
            raise SystemExit(f"Matched replay missing dependency: {error.name}") from None
        raise SystemExit("Matched replay failed (ModuleNotFoundError)") from None
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, ImportError) as error:
        raise SystemExit(f"Matched replay failed ({type(error).__name__})") from None
