# Naql-9B training recipe

Naql-9B is checkpoint 30 of a cold LoRA fit from Qwen3.5-9B. The recipe packages the original BuildGood #208 fit worker from commit `56369604958b72cae264854e6f6b5bb9f92267a4` with a local Docker launcher. The worker runs the Halo trainer on one H200 and vLLM rollouts on the other. NCCL synchronizes weights after each optimizer update. The Docker launcher uses a local results directory and the historical image digest. [Halo training source](https://github.com/whitecircle/halo/commit/d18283633f241412d888c2d9a3c3858698be38bd)

## Run

Use a Linux x86-64 host with two NVIDIA H200s, a CUDA-compatible NVIDIA driver, Docker with NVIDIA Container Toolkit, and working storage for model weights, checkpoints, the image and the rollout environment. The historical allocation had 16 CPUs and 96 GiB of RAM. The worker uses an anonymous public ECR pull and downloads public model weights, Halo source, the Quran detector release and Python packages. The command uses local files for all project inputs. [Halo container guidance](https://github.com/whitecircle/halo#installation)

Stage the exact input directories described below. Verify them from the submission root before starting.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 recipe/reproduce.py check inputs/frozen inputs/balanced-pool
```

Run the fit from the stock checkpoint.

```sh
bash recipe/run.sh inputs/frozen inputs/balanced-pool artifacts/fit
```

From inside the pinned Halo image, use the paths where you staged the inputs.

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python3 recipe/reproduce.py fit bg208-qwen9b-fit-reproduction --frozen inputs/frozen --balanced inputs/balanced-pool --output artifacts/fit
```

The in-container command creates temporary `/frozen` and `/balanced` symlinks for the original worker. Run it as the image's default user, with both paths free and with write access to the container root. Docker's host launcher instead provides those paths as read-only mounts.

The default output is under `artifacts/fit/bg208-qwen9b-fit-reproduction`. For the shell launcher a fifth argument sets the deadline in minutes after supplying a fresh run ID as the fourth argument. The default deadline is 220 minutes. The historical trainer reported 105m 19s of training time, with additional startup and closeout time.

Check `terminal.json` for 30 completed optimizer updates and exit code 0, `checkpoint-30/adapter_model.safetensors` for the result, and `checkpoint-30-direction.json` for the fresh-serving check. The recipe verifies the checkpoint receipt and base weight hashes. Stochastic rollouts and GPU kernels can yield different adapter bytes on a rerun. The submitted adapter SHA-256 is recorded separately in [pins.json](pins.json).

## Required inputs

| Path | Contents and provenance |
|---|---|
| `inputs/balanced-pool/` | The exact #208 selection from Nano ASR and registered references, with `manifest.json`, `training.jsonl`, `sampler.jsonl`, `schedule.json`, `audit.json` and `blocked.json`. The manifest binds 6,646 candidate training windows. The seeded schedule binds 60 attempts with four source-check and four commentary windows per attempt, each sampled four times. The submitted run consumed 240 distinct windows in 30 attempts. |
| `inputs/frozen/experiment.json` | The original #152 a02 configuration. It fixes the system prompt, policy clocks, index digests, and the reference configuration used to build the #208 fit. |
| `inputs/frozen/pool/` | The original a02 `receipt.json`, `training.jsonl`, `validation.jsonl`, `controls.jsonl` and `reservations.json`. The worker verifies the a02 pool and reads eight calibration windows to build fixed serving probes. Training draws come from the #208 schedule. |
| `inputs/frozen/source/` | The pinned `manifest.json` and `sources.sqlite` used by the environment's scripture lookup and display verifier. |
| [worker/](worker/) | Runtime code copied from the original worker archive and the seven overlays applied at BuildGood commit `56369604958b72cae264854e6f6b5bb9f92267a4`. [WORKER-SHA256SUMS](WORKER-SHA256SUMS) records each included file. |

The public dataset gives the 240 consumed windows in update order, the publisher references and ASR hashes, and 503 of the 507 selected English labels. Its instructions recover the four withheld selected labels and rebuild the source index from publisher editions. Some publisher downloads require an account. The local launcher also validates the original 6,646-window balanced pool and 60-attempt schedule, the original a02 experiment and its pool, and eight calibration windows. The dataset snapshot does not supply those exact prepared input directories. An end-to-end training rerun using only the public release remains unverified. [Public dataset and reconstruction steps](https://huggingface.co/datasets/younos/Naql-Halo-Dataset/tree/2ca5820b495272d1516933cb22ed44167d2fb65a)

## Training configuration

The worker builds the full runtime YAML from the pinned Halo preset and the archived a02 experiment, then writes it to `frozen-config.yaml`. The base model is `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. The recipe uses BF16 environmental GRPO with AdamWBF16, seed 20261208, constant learning rate 3e-5, zero warm-up and accumulation 32. The attention adapter targets `q_proj`, `k_proj`, `v_proj` and `o_proj` with rank 64, alpha 128 and dropout 0.05. The rollout server uses vLLM 0.32.0 with the native Qwen chat template, the `qwen3_xml` tool parser, thinking disabled, 0.7 temperature, 8,192 context tokens, 1,024 tokens per turn and 4,096 tokens per episode.

The historical runtime installs vLLM and Halo's NCCL pin into a separate environment, then applies the pinned Halo vLLM compatibility patches. The base trainer dependencies are fixed by the image digest. The rollout environment's transitive dependencies follow the historical install commands. The code pins both the DeBERTa NLI revision and its file hashes, and checks the Quran detector release archive by platform. The original checkpoint-five and checkpoint-30 serving direction checks remain active. Checkpoints are recorded every five completed updates.

## Verification

The offline checks verified the worker hashes, the 6,646-window pool, all 60 attempts, the a02 pool and eight calibration windows, and the original SQLite source digest. A modified schedule was rejected. The same code resolved the expected configuration with a local copy of the pinned Halo source. The Docker launcher passed a shell syntax check and a mocked argument check. The portable launcher has not been run on GPUs.

## Original trainer configuration

[The archived YAML](frozen-config.yaml) is the exact file recovered from the completed Modal run. The launcher regenerates the temporary paths on each execution. The top-level model is Qwen3.5-9B. The older model name nested under `environment_kwargs.stock_experiment` identifies the inherited environment configuration. The 60 scheduled attempts allow for skipped updates. The trainer stops at 30 completed updates and performs its own checkpoint saves.
