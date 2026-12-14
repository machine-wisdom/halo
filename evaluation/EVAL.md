# Evaluate Naql-9B

## Regrade the six archived runs on CPU

From the submission checkout in the Halo image, run the evaluator with the release’s saved caption events and aligned annotations. It downloads the pinned DeBERTa checker and verifies its artifacts. Regrading runs on CPU.

```sh
python3 evaluation/eval.py --regrade-all
```

For an optional standalone check outside Halo, use uv to run the original archive scorer from the pinned [Hugging Face release](https://huggingface.co/datasets/younos/Naql-Halo-Dataset/tree/2ca5820b495272d1516933cb22ed44167d2fb65a).

```sh
uv run --script https://huggingface.co/datasets/younos/Naql-Halo-Dataset/resolve/2ca5820b495272d1516933cb22ed44167d2fb65a/run_naql.py --regrade-all
```

The evaluator reconstructs both commentary scores from the archive's caption events. The headline is the percentage of 794 exactly aligned meanings faithfully conveyed. These meanings are drawn from 1,565 declared meanings across 419 scored passages. The secondary score counts passages with at least one surviving nonempty English commentary caption among 375 with complete commentary references and no registered quotations. The archive includes three seed settings for each model. All six regraded results matched the historical meaning and coverage counts.

The JSON output includes each run’s numerators, denominators and percentages, and the mean for each model alias. Add `--output /path/to/new-result.json` to save the detailed report. For one archive, pass `--regrade --model caption-stock --seed 20261208`. Tool-use counts, scripture safety and chrF2 are recorded separately. [Paired results](../competition/SUBMISSION.md#result) · [Additional measures](../competition/submission.yaml)

## Generate and grade a new arm

Use the official images `public.ecr.aws/whitecircle/halo:vllm-0.32.0` and `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Both use the checkout’s source under `evaluation/naql`. The launcher checks the pinned archive hash and extracts only its data. The live command uses the images’ own Python and packages.

For one command from a Linux checkout with NVIDIA Docker, use `bash evaluation/run-halo.sh --model caption-stock --seed 20261208`. The wrapper creates a private bridge, starts the server, waits for both aliases, runs the evaluator and removes both containers. It prints the result to standard output. It does not expose a host port.

For an existing two-container setup, mount the checkout in both containers and use Python as the entry point. Start the official Halo vLLM 0.32.0 companion on a private network with `python3 evaluation/eval.py --serve --host 0.0.0.0 --port 8000`. In Halo hopper-1.3.0, point `VLLM_SERVER_URL` at that server. The evaluator prepares the frozen ASR and citation inputs anonymously and scores both commentary measures without installing packages. Wait until `/v1/models` lists both aliases. Run the manifest command in the Hopper container.

Run each model on the same three seeds, `20261208`, `20261209` and `20261210`. Use `caption-adapter` for the trained arm.

```sh
python3 evaluation/eval.py --model caption-stock --seed 20261208
```

Use `python3 evaluation/eval.py --prepare-only` to fetch and verify replay resources before an inference run. Then `python3 evaluation/naql/check_displays.py` checks the counter, cached lookups and display behavior against a simulated server. For an existing compatible server, pass `--server-url http://127.0.0.1:8000` or set `VLLM_SERVER_URL`. Use an endpoint authorized to receive the evaluation transcripts. The measured serving configuration used one H200, vLLM 0.32.0, BF16, the same base snapshot and prompt for the two arms, a 16,384-token context, greedy decoding, reasoning disabled and a 1,024-token turn limit. It replayed 423 streams at the recorded input timings with up to 48 in flight. If vLLM rejects a prompt that exceeds its input context, the session keeps the previous captions for that turn and increments `context_limit_hold_count`. This matches the original replay policy. Other HTTP errors, network failures and malformed replies fail the run. Run `python3 evaluation/naql/check_context.py` to test this distinction. Greedy responses can vary with serving.

Preparation combines the bundled 168 timed Ali Gomaa and SAT Nano inputs with the pinned public DAR archive for 255 more streams. It checks each ASR block against the frozen manifest. Live scripture lookup uses pinned public citation resources by default. When the public index matches another complete verse, the evaluator keeps its reference, withholds the missing display and continues. The JSON field `quran_display_withheld_count` counts those lookups, excluding cache hits. Use `--source-index` with the full historical index to supply every display. [Input preparation, source rights and citation reconstruction](https://huggingface.co/datasets/younos/Naql-Halo-Dataset/tree/2ca5820b495272d1516933cb22ed44167d2fb65a)

The archived scores were reproduced on CPU. Fresh inference on a clean GPU host remains unverified.
