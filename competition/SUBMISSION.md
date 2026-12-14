# Naql LLM · Improving live Arabic-to-English interpretation with GRPO

**White Circle Halo Competition · ft-hf · Modal and Baseten**  
Team lead: @timeleft--  
Public fork branch: [machine-wisdom/halo · work](https://github.com/machine-wisdom/halo/tree/work)  
Base model: `Qwen/Qwen3.5-9B`

Naql LLM interprets live Khutbah speech from Arabic ASR text, including recognition errors. We used Halo GRPO to train a rank-64 LoRA adapter to wait, emit English or request a source lookup. We held the incremental session and fluent prompt fixed across models. We scored the raw session before the application added source cards or filled gaps.

[Public write-up](https://huggingface.co/spaces/younos/Naql-Halo-2026) · [Interactive demo](https://machine-wisdom.ai/naql-llm/demo/) · [Regraded results](../evaluation/archived-regrade.json)

## Result

**Faithful English commentary rose from 5.0% to 58.6% of 794 eligible meanings.** The pinned DeBERTa checker credited an average of 39.33 meanings per stock run and 465 per Naql-9B run. Final caption coverage rose from 7.4% to 97.6% across 375 commentary-only passages. A single surviving nonempty English caption counts toward coverage. The model also produced more unsafe displays, often by translating over quotations.

| Evaluation seed | Faithful meanings out of 794 | Covered out of 375 | Tool usage count | Unsafe displays |
|---|---:|---:|---:|---:|
| 20261208 | 35 → 465 | 27 → 365 | 782 → 20 | 13 → 48 |
| 20261209 | 45 → 469 | 31 → 366 | 771 → 25 | 14 → 48 |
| 20261210 | 38 → 461 | 25 → 367 | 832 → 25 | 15 → 49 |

Stock → Naql-9B. Each pair shared one H200, BF16, greedy decoding, a 16,384-token context, a 1,024-token turn cap and up to 48 concurrent passages. We scored 419 of 423 streams. The 375 commentary-only passages had complete references. Tool usage counts source lookups. The same automated meaning checker contributed to the training reward. Three runs test repeatability of one checkpoint. They do not establish human preference.

## Reproduce

On two H200s we trained for 30 updates with eight windows and four candidates each. Trainer time was 105.32 minutes. The local launcher runs the original worker in the pinned Halo image after you stage and verify the historical inputs. The public dataset documents reconstruction of the consumed windows and labels. The prepared full pool and calibration inputs are required for the exact training rerun. [Training recipe and input requirements](../recipe/README.md)

```sh
bash recipe/run.sh inputs/frozen inputs/balanced-pool artifacts/fit
```

Regrade both English commentary measures from the six saved model outputs on CPU. From an empty directory with uv installed, use the public command.

```sh
uv run --script https://huggingface.co/datasets/younos/Naql-Halo-Dataset/resolve/2ca5820b495272d1516933cb22ed44167d2fb65a/run_naql.py --regrade-all
```

From the competition checkout, the equivalent command is

```sh
python3 evaluation/eval.py --regrade-all
```

Start the official Halo vLLM 0.32.0 companion on a private network with `python3 evaluation/eval.py --serve --host 0.0.0.0 --port 8000`. In Halo hopper-1.3.0, point `VLLM_SERVER_URL` at that server. The evaluator prepares the frozen ASR and citation inputs anonymously and scores both commentary measures without installing packages. Change `caption-stock` to `caption-adapter` for the trained arm and repeat with all three seeds. [Evaluation setup and outputs](../evaluation/EVAL.md)

```sh
python3 evaluation/eval.py --model caption-stock --seed 20261208
```

## Attribution

Baseten served reference authors and reviewers. Modal ran training and evaluation. We used Halo, Qwen, Cohere Nano, DeBERTa NLI, SacreBLEU, Bridges via Tarteel QUL and the Leeds–King Saud Hadith Corpus. See [manifest](submission.yaml) for sources and additional measurements.

## Acknowledgment

- Rules read and accepted by: @timeleft--, 2026-12-14
