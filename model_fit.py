#!/usr/bin/env python3
"""model-fit-check: will an LLM's weights plus KV cache fit in this much memory?

All sizes are decimal gigabytes: 1 GB = 1e9 bytes (not GiB).
Results are estimates; real runtimes need extra memory.
"""
import argparse
import json
import math
import sys

GB = 1e9

# Architecture values as published on the public model cards.
PRESETS = {
    "llm-jp-8b": {"params_b": 8.59, "layers": 32, "hidden": 4096, "heads": 32, "kv_heads": 8},
    "llm-jp-33b": {"params_b": 33.22, "layers": 64, "hidden": 5120, "heads": 40},
}


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _number(name, value, allow_zero=False):
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        kind = "zero or more" if allow_zero else "greater than zero"
        raise ValueError(f"{name} must be a finite number {kind}, got {value!r}")


def weights_gb(params_b, bits):
    """Size of the weights in GB at an effective number of bits per weight."""
    return params_b * 1e9 * bits / 8 / GB


def head_dim(hidden, heads):
    """Per-head dimension. hidden must divide evenly by heads."""
    _positive_int("hidden", hidden)
    _positive_int("heads", heads)
    if hidden % heads:
        raise ValueError(f"hidden ({hidden}) is not divisible by heads ({heads})")
    return hidden // heads


def kv_cache_bytes(layers, kv_heads, dim, context, batch=1, kv_bytes=2):
    """KV cache size in bytes. The leading 2 is one key and one value tensor."""
    return 2 * layers * kv_heads * dim * context * batch * kv_bytes


def total_gb(weights, kv, overhead_pct):
    """Weights plus KV cache, with a percentage overhead applied to both."""
    return (weights + kv) * (1 + overhead_pct / 100)


def max_context(weights, kv_bytes_per_token, vram_gb, overhead_pct):
    """Largest context (whole tokens, all batch entries) that fits; 0 if none."""
    def fits(tokens):
        kv = kv_bytes_per_token * tokens / GB
        return total_gb(weights, kv, overhead_pct) <= vram_gb

    room = vram_gb / (1 + overhead_pct / 100) - weights
    tokens = max(0, math.floor(room * GB / kv_bytes_per_token))
    # Floating point can leave the closed-form answer off by one at the boundary.
    for _ in range(4):
        if tokens > 0 and not fits(tokens):
            tokens -= 1
        elif fits(tokens + 1):
            tokens += 1
        else:
            break
    return tokens


def estimate(params_b, bits, layers, hidden, heads, context, vram_gb,
             kv_heads=None, batch=1, kv_bytes=2, overhead_pct=5):
    """Return {"inputs": {...}, "results": {...}}. Raises ValueError on bad input."""
    if kv_heads is None:
        kv_heads = heads
    _number("params_b", params_b)
    _number("bits", bits)
    _number("kv_bytes", kv_bytes)
    _number("vram_gb", vram_gb)
    _number("overhead_pct", overhead_pct, allow_zero=True)
    for name, value in (("layers", layers), ("kv_heads", kv_heads),
                        ("context", context), ("batch", batch)):
        _positive_int(name, value)
    dim = head_dim(hidden, heads)
    if kv_heads > heads:
        raise ValueError(f"kv_heads ({kv_heads}) cannot exceed heads ({heads})")

    try:
        weights = weights_gb(params_b, bits)
        per_token = kv_cache_bytes(layers, kv_heads, dim, 1, batch, kv_bytes)
        kv = per_token * context / GB
        total = total_gb(weights, kv, overhead_pct)
        if not math.isfinite(total):
            raise ValueError("inputs are too large to compute")
        longest = max_context(weights, per_token, vram_gb, overhead_pct)
    except OverflowError:
        raise ValueError("inputs are too large to compute") from None

    return {
        "inputs": {
            "params_b": params_b, "bits": bits, "layers": layers,
            "hidden": hidden, "heads": heads, "kv_heads": kv_heads,
            "context": context, "batch": batch, "kv_bytes": kv_bytes,
            "overhead_pct": overhead_pct, "vram_gb": vram_gb,
        },
        "results": {
            "head_dim": dim,
            "weights_gb": weights,
            "kv_cache_gb": kv,
            "overhead_gb": total - weights - kv,
            "total_gb": total,
            "headroom_gb": vram_gb - total,
            "fits": total <= vram_gb,
            "max_context": longest,
        },
    }


def format_human(report):
    i, r = report["inputs"], report["results"]
    lines = [
        f"Verdict:      {'FIT' if r['fits'] else 'DOES NOT FIT'}",
        f"Weights:      {r['weights_gb']:.2f} GB",
        f"KV cache:     {r['kv_cache_gb']:.2f} GB "
        f"(context {i['context']}, batch {i['batch']})",
        f"Overhead:     {r['overhead_gb']:.2f} GB ({i['overhead_pct']:g}%)",
        f"Total:        {r['total_gb']:.2f} GB",
        f"Available:    {i['vram_gb']:.2f} GB",
        f"Headroom:     {r['headroom_gb']:.2f} GB",
        f"Max context:  {r['max_context']} tokens",
        "Estimate only. 1 GB = 1e9 bytes.",
    ]
    if total_gb(r["weights_gb"], 0, i["overhead_pct"]) > i["vram_gb"]:
        lines.insert(-1, "Note:         weights plus overhead alone exceed the available memory.")
    return "\n".join(lines)


def build_parser():
    p = argparse.ArgumentParser(
        prog="model_fit.py",
        description="Estimate whether LLM weights plus KV cache fit in memory "
                    "(1 GB = 1e9 bytes).")
    p.add_argument("--preset", choices=sorted(PRESETS),
                   help="fill params-b, layers, hidden and heads; explicit flags win")
    p.add_argument("--params-b", type=float, help="parameters in billions")
    p.add_argument("--bits", type=float, required=True,
                   help="effective bits per weight (16 BF16, 8 FP8, 4.5 approx Q4)")
    p.add_argument("--layers", type=int)
    p.add_argument("--hidden", type=int, help="hidden size")
    p.add_argument("--heads", type=int, help="attention heads")
    p.add_argument("--kv-heads", type=int, help="key/value heads (default: heads)")
    p.add_argument("--context", type=int, required=True, help="tokens per sequence")
    p.add_argument("--batch", type=int, default=1, help="parallel sequences (default 1)")
    p.add_argument("--kv-bytes", type=float, default=2,
                   help="bytes per KV element (default 2)")
    p.add_argument("--overhead-pct", type=float, default=5,
                   help="overhead on weights+KV (default 5)")
    p.add_argument("--vram-gb", type=float, required=True,
                   help="available VRAM or RAM in GB")
    p.add_argument("--json", action="store_true", help="print JSON")
    return p


def main(argv=None):
    """Exit status: 0 fits, 1 does not fit, 2 bad input."""
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    preset = args.pop("preset")
    as_json = args.pop("json")
    for key, value in PRESETS.get(preset, {}).items():
        if args[key] is None:
            args[key] = value
    missing = [k for k in ("params_b", "layers", "hidden", "heads") if args[k] is None]
    if missing:
        flags = ", ".join("--" + k.replace("_", "-") for k in missing)
        parser.error(f"missing {flags} (or use --preset)")
    try:
        report = estimate(**args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if as_json else format_human(report))
    return 0 if report["results"]["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
