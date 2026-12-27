# model-fit-check

The size of a weights file is not the memory you need to run the model. The model also
keeps a KV cache that grows with every token of context, and at long context it can be
larger than the quantized weights.

For example, an 8.59B model at about 4.5 bits per weight has 4.83 GB of weights. With
32 layers, 8 KV heads, head size 128 and a 2-byte KV cache, 32,768 tokens of context
need another 4.29 GB.

`model-fit-check` adds the two, says whether they fit, and reports the longest context
that does. It needs Python 3 and only the standard library.

## Usage

```sh
# Does llm-jp-8b at about Q4 fit in 24 GB with 32k context?
python3 model_fit.py --preset llm-jp-8b --bits 4.5 --context 32768 --vram-gb 24

# llm-jp-33b in FP8, four parallel sequences, JSON output
python3 model_fit.py --preset llm-jp-33b --bits 8 --context 8192 --batch 4 --vram-gb 80 --json

# Any model, here with grouped-query attention (8 KV heads, 32 attention heads)
python3 model_fit.py --params-b 8 --bits 16 --layers 32 --hidden 4096 --heads 32 \
    --kv-heads 8 --context 16384 --vram-gb 24
```

| Flag | Meaning | Default |
| --- | --- | --- |
| `--params-b` | parameters, in billions | from preset |
| `--bits` | effective bits per weight: 16 BF16, 8 FP8, 4.5 approximate Q4 | required |
| `--layers`, `--hidden`, `--heads` | architecture | from preset |
| `--kv-heads` | key/value heads | same as `--heads` |
| `--context` | tokens per sequence | required |
| `--batch` | parallel sequences | 1 |
| `--kv-bytes` | bytes per KV element | 2 |
| `--overhead-pct` | margin added to weights plus KV | 5 |
| `--vram-gb` | available VRAM or RAM | required |
| `--preset` | `llm-jp-8b` or `llm-jp-33b` | none |
| `--json` | print all inputs and results as JSON | off |

Exit status: `0` fits, `1` does not fit, `2` bad input.

From Python:

```python
from model_fit import estimate

report = estimate(params_b=8.59, bits=4.5, layers=32, hidden=4096, heads=32,
                  context=32768, vram_gb=24)
print(report["results"]["fits"], report["results"]["max_context"])
```

`index.html` is the same calculator as a single page. Open the file in a browser.

## Formula

All GB are decimal: 1 GB = 1e9 bytes. A "24 GB" GPU is often 24 GiB, so check the
amount your runtime reports as free and convert it to decimal GB.

```
head_dim   = hidden / heads                      (must divide evenly)
weights_gb = params_b * 1e9 * bits / 8 / 1e9
kv_bytes_total = 2 * layers * kv_heads * head_dim * context * batch * kv_bytes
total_gb   = (weights_gb + kv_bytes_total / 1e9) * (1 + overhead_pct / 100)
headroom   = vram_gb - total_gb
fits       = total_gb <= vram_gb
```

The maximum context is the largest whole number of tokens per sequence for which
`total_gb <= vram_gb`, with the same batch and overhead. It is 0 if not even one
token fits.

## Presets

| Preset | Parameters | Layers | Hidden | Heads |
| --- | --- | --- | --- | --- |
| `llm-jp-8b` | 8.59B (8,590,200,832) | 32 | 4096 | 32 |
| `llm-jp-33b` | 33.22B | 64 | 5120 | 40 |

These architecture values come from the public model card and config.json (the 8B model uses 8 KV heads). The 33B preset assumes KV heads equal
to attention heads. Explicit flags override preset values.

## Limits

- This is an estimate, not a guarantee that a model will load or run.
- Real runtimes add buffers, memory fragmentation and activations. The 5% default
  overhead may be too low for your runtime; raise it with `--overhead-pct`.
- `--bits` is an average. Quantized files mix formats, so use
  `file size in bytes * 8 / parameter count` when you have the file.
- The KV formula assumes every layer caches the full context. Sliding-window attention,
  paged or shared caches and other designs need different amounts.
- The maximum context is a memory limit only. It can exceed the context length the model
  supports.
- One memory pool is assumed. Multi-GPU splits and CPU offload are not modelled.

## Tests

```sh
python3 -m unittest -v
```

One test compares the JavaScript in `index.html` with the Python results. It is skipped
if Node.js is not installed.

## Screenshots

The 8B preset at about Q4 with full 65,536-token context in 16 GB:

![model-fit-check showing FIT for the 8B preset at 65,536 context in 16 GB](docs/images/fit.png)

A 33.22B model at about Q4 in 24 GB, where the KV cache pushes it over:

![model-fit-check showing DOES NOT FIT for a 33.22B model in 24 GB](docs/images/does-not-fit.png)
