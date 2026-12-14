"""Run matched stock ASR arms through the ordinary rolling caption policy."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
from queue import Queue
from threading import Event
from time import monotonic, sleep as real_sleep
from urllib.error import HTTPError

from incremental_caption import action_tools, commentary_tools
from passage_run import request, tools
from rolling_caption import RollingCaption
from verify_rolling_dar import NANO_FILES, NANO_REVISION


ROOT = Path(__file__).resolve().parents[3]
RATE = 16_000
BYTES_PER_SAMPLE = 4
QWEN_MODEL = "Qwen/Qwen3.6-35B-A3B"
QWEN_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
QWEN_SERVED_NAME = "qwen35b"
STOCK_ASR = {
    "nano": (NANO_REVISION, NANO_FILES),
    "2b": ("48365bd792a8542f8a833ee468c261106a9dc80d", json.loads(
        (ROOT / "replay/punctuation-benchmark/parent-sha256.json").read_bytes()
    )),
}


def checked_stock(directory, variant):
    """Bind all decoding files to the registered stock snapshot before loading."""
    if variant not in STOCK_ASR:
        raise ValueError("Expected stock ASR variant nano or 2b")
    directory = Path(directory)
    revision, files = STOCK_ASR[variant]
    metadata = directory / ".cache/huggingface/download/model.safetensors.metadata"
    if metadata.read_text().splitlines()[:1] != [revision]:
        raise ValueError("Stock ASR snapshot revision does not match its download receipt")
    for filename, expected in files.items():
        with (directory / filename).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Stock ASR artifact digest changed")
    return {"variant": variant, "revision": revision, "weights_sha256": files["model.safetensors"]}


class StockDecoder:
    def __init__(self, directory, variant, device):
        self.receipt = checked_stock(directory, variant)

        import numpy
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self._np, self._torch, self._device = numpy, torch, device
        self._processor = AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
        ).to(device).eval()

    def _decode(self, pcm):
        processor = self._processor
        prompt = processor.apply_transcription_request([pcm], language="ar", tokenize=False)
        inputs = processor(audio=[pcm], text=prompt, sampling_rate=RATE, return_tensors="pt").to(self._device)
        chunks = inputs.pop("audio_chunk_index")
        with self._torch.inference_mode():
            predicted = self._model.generate(**inputs, do_sample=False).cpu()
        text, = processor.decode(predicted, audio_chunk_index=chunks, skip_special_tokens=True)
        return text.split()

    def __call__(self, block):
        samples_per_ms = RATE // 1000
        expected_samples = (block.end_ms - block.start_ms) * samples_per_ms
        samples, trailing = divmod(len(block.audio), BYTES_PER_SAMPLE)
        missing = expected_samples - samples
        # The matched schedule marks its terminal speech block and rounds
        # a fractional last millisecond up without padding or dropping PCM.
        fractional_end = block.speech_boundary and 0 < missing < samples_per_ms
        if not samples or trailing or (missing != 0 and not fractional_end):
            raise ValueError("Block must contain the claimed duration of mono 16 kHz f32le PCM")
        pcm = self._np.frombuffer(block.audio, dtype="<f4")
        if not self._np.isfinite(pcm).all():
            raise ValueError("Block PCM contains a non-finite sample")
        return self._decode(pcm)

    def warmup(self):
        self._decode(self._np.zeros(RATE, dtype=self._np.float32))


def make_stock_decoder(model_dir, variant, *, device="cpu"):
    """Load one untuned model with the exact shared greedy Arabic settings."""
    return StockDecoder(Path(model_dir), variant, device)


class QwenTranslator:
    """One reasoning-off stock Qwen policy, reachable exclusively over loopback."""

    def __init__(self, port, *, model=QWEN_SERVED_NAME, reasoning_effort="none", historical=False,
                 commentary_only=False):
        if type(port) is not int or not 1 <= port <= 65_535 or not model:
            raise ValueError("Use a valid loopback Qwen model endpoint")
        if reasoning_effort != "none":
            raise ValueError("The matched stock policy uses reasoning off")
        if historical and commentary_only:
            raise ValueError("The historical policy requires lookup tools")
        self.port = port
        self.model = model
        self.tools = (tools(inclusive=True) if historical else
                      commentary_tools() if commentary_only else action_tools())

    def __call__(self, messages):
        response = request(self.port, {
            "model": self.model,
            "messages": messages,
            "tools": self.tools,
            "tool_choice": "auto",
            "temperature": 0,
            "seed": 20261208,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        if response.get("model") != self.model:
            raise ValueError("Unexpected loopback model alias")
        choice, = response["choices"]
        message = choice["message"]
        if choice.get("finish_reason") not in {"stop", "tool_calls"}:
            # A partial JSON string or tool call must not authorize a caption.
            return {"content": None}
        return {key: message[key] for key in ("content", "tool_calls") if key in message}


def replay(index, schedule, decoder, translator, *, source_origin_ms, monotonic_origin,
           clock=monotonic, sleep=real_sleep, historical=False, on_release=None,
           release_receipts=False, boundary_retry=False, prompt_suffix="", incremental_session=None,
           capture_requests=False):
    """Pace one arm against its monotonic input clock and return a private trace.

    Schedule entries are (relative arrival milliseconds, AudioBlock). A producer
    releases audio against the input clock even while the serial caption kernel
    is busy. Arrival and worker handling are recorded separately. With
    capture_requests, the private trace includes model messages and HTTP errors.
    """
    decode_blocks = []
    publications = []
    policy_turns = []

    def timed_decode(block):
        started = clock()
        words = list(decoder(block))
        decode_blocks.append({
            "sequence": block.sequence, "start_ms": block.start_ms, "end_ms": block.end_ms,
            "decode_s": round(clock() - started, 9),
        })
        return words

    def timed_translate(messages):
        started = clock()
        turn = {"messages": deepcopy(messages)} if capture_requests else {}
        try:
            return translator(messages)
        except HTTPError as error:
            with error:
                if capture_requests:
                    body = error.read(65_537)
                    turn["http_error"] = {"status": error.code, "body": body[:65_536].decode("utf-8", "replace")}
                    if len(body) > 65_536:
                        turn["http_error"]["truncated"] = True
            turn["status"] = "transport_error"
            raise
        except OSError:
            turn["status"] = "transport_error"
            raise
        finally:
            turn["elapsed_s"] = round(clock() - started, 9)
            policy_turns.append(turn)

    def publish(event):
        publications.append(event)
        if on_release is not None:
            on_release(deepcopy(event))

    engine = RollingCaption(
        index, timed_decode, timed_translate, source_origin_ms=source_origin_ms,
        monotonic_origin=monotonic_origin, clock=clock, incremental=not historical,
        on_release=publish, release_receipts=release_receipts, boundary_retry=boundary_retry,
        prompt_suffix=prompt_suffix, incremental_session=incremental_session,
    )
    arrivals = []
    ready = Queue()
    cancelled = Event()

    def release_audio():
        previous_arrival = 0
        try:
            for scheduled_at_ms, block in schedule:
                if type(scheduled_at_ms) is not int or scheduled_at_ms < previous_arrival:
                    raise ValueError("Scheduled arrivals must be nondecreasing integer milliseconds")
                if scheduled_at_ms < block.end_ms - source_origin_ms:
                    raise ValueError("Audio cannot arrive before its sampled source endpoint")
                previous_arrival = scheduled_at_ms
                wait = monotonic_origin + scheduled_at_ms / 1000 - clock()
                if wait > 0:
                    if sleep is real_sleep:
                        cancelled.wait(wait)
                    else:
                        sleep(wait)
                if cancelled.is_set():
                    break
                observed = round((clock() - monotonic_origin) * 1000, 6)
                ready.put((scheduled_at_ms, observed, block))
        finally:
            ready.put(None)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dar-input") as pool:
        producer = pool.submit(release_audio)
        try:
            for scheduled_at_ms, observed, block in iter(ready.get, None):
                handled = round((clock() - monotonic_origin) * 1000, 6)
                arrivals.append({
                    "sequence": block.sequence, "scheduled_at_ms": scheduled_at_ms,
                    "arrived_at_ms": observed, "handled_at_ms": handled,
                    **engine.submit(block),
                })
            producer.result()
        finally:
            cancelled.set()

    return {
        **({} if historical else {"messages": engine.messages}),
        "complete": engine.closed, "clock_origin_monotonic_s": monotonic_origin,
        "source_origin_ms": source_origin_ms, "source_index_sha256": index.digest,
        "arrivals": arrivals, "decode_blocks": decode_blocks, "policy_turns": policy_turns,
        "events": publications, "input_words": [asdict(word) for word in engine.words],
        "attempts": engine.attempts, "receipts": engine.receipts, "records": engine.records,
    }
