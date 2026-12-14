"""Quantify policy movement on matched next-token distributions."""

import argparse
from math import exp, fsum, isfinite, log, sqrt
import json
from pathlib import Path

def read(path):
    return json.loads(path.read_bytes())


def partition_kl(stock, candidate):
    """KL(stock || candidate) on shared tokens plus one bucket for the remaining mass."""
    shared = sorted(stock.keys() & candidate.keys())
    if not shared or any(not isfinite(model[key]) or model[key] > 0
                         for model in (stock, candidate) for key in shared):
        raise ValueError("KL needs finite matched token log probabilities")
    p, q = ([exp(model[key]) for key in shared] for model in (stock, candidate))
    p_tail, q_tail = 1 - fsum(p), 1 - fsum(q)
    if min(p_tail, q_tail) <= 0:
        raise ValueError("Incomplete top-token data cannot imply zero residual mass")
    divergence = fsum(exp(stock[key]) * (stock[key] - candidate[key]) for key in shared)
    divergence += p_tail * log(p_tail / q_tail)
    return {
        "kl_stock_to_candidate_lower_bound_nats": max(0, divergence),
        "common_token_count": len(shared),
        "stock_other_mass": p_tail, "candidate_other_mass": q_tail,
    }


def effective_norm(directory, initial=None):
    """Frobenius norm of the scaled LoRA update versus stock or a warm adapter."""
    from contextlib import ExitStack
    from safetensors import safe_open
    import torch

    def components(path):
        config = read(path / "adapter_config.json")
        if config.get("use_dora") or config.get("rank_pattern") or config.get("alpha_pattern"):
            raise ValueError("Effective norm expects uniformly scaled linear LoRA")
        rank, alpha = config["r"], config["lora_alpha"]
        scale = alpha / (sqrt(rank) if config.get("use_rslora") else rank)
        return rank, scale

    def factors(adapter, a_key, rank, scale):
        a = adapter.get_tensor(a_key).double()
        b = adapter.get_tensor(a_key.replace(".lora_A.", ".lora_B.")).double()
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError("Adapter tensor rank differs from its config")
        return a, scale * b

    parts = []
    with ExitStack() as stack:
        adapter = stack.enter_context(safe_open(directory / "adapter_model.safetensors", framework="pt", device="cpu"))
        start = None
        if initial is not None:
            start = stack.enter_context(safe_open(initial / "adapter_model.safetensors", framework="pt", device="cpu"))
            if set(start.keys()) != set(adapter.keys()):
                raise ValueError("Warm adapter keys differ from the saved adapter")
        for a_key in sorted(k for k in adapter.keys() if ".lora_A." in k):
            a, b = factors(adapter, a_key, *components(directory))
            if start is not None:
                old_a, old_b = factors(start, a_key, *components(initial))
                a, b = torch.cat([a, old_a], dim=0), torch.cat([b, -old_b], dim=1)
            parts.append(((a @ a.T) * (b.T @ b)).sum().item())
    if not parts:
        raise ValueError("No compatible LoRA weight pairs")
    return sqrt(max(0, fsum(parts)))


def distribution(path):
    return {tuple(key): value for key, value in read(path)["scores"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "candidate", "checkpoints"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    from training.verify_v3_adapter import verify_checkpoint

    checkpoint = verify_checkpoint(args.checkpoints, args.step)
    result = partition_kl(distribution(args.stock), distribution(args.candidate))
    result["maximum_lora_b_l2_norm"] = checkpoint["maximum_b_norm"]
    result["effective_adapter_l2_norm"] = effective_norm(args.checkpoints / checkpoint["directory"])
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
