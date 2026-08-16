# Quantization Throughput Benchmark: Qwen3.8-27B (GGUF / llama.cpp)

A controlled comparison of three K-quant variants of a 27.32 B-parameter Qwen model
running under `llama.cpp` on a heterogeneous dual-GPU Pascal node.

> **Scope note.** This study measures **throughput only** (prefill and decode speed).
> It does **not** measure output quality, perplexity, or downstream task accuracy.
> Conclusions about "which quant is best" cannot be drawn from this data alone —
> see [§7 Limitations](#7-limitations).

---

## 1. Abstract

Three quantizations of the same 27.32 B-parameter checkpoint — `UD-Q3_K_XL` (3.93 bpw),
`Q4_K_M` (5.01 bpw), and `UD-Q4_K_XL` (5.25 bpw) — were benchmarked under identical
runtime configuration. Across a **33.3 % spread in model size**, prefill throughput varied
by only **1.08 %** and decode throughput by only **4.28 %**.

The near-invariance of decode speed with respect to model size contradicts the standard
memory-bandwidth-bound model of autoregressive decoding. We show that on this hardware the
decode phase is **compute/dequantization-bound rather than bandwidth-bound**, and that the
smaller quant therefore yields far less speedup than naive roofline reasoning predicts.

---

## 2. Experimental Setup

### 2.1 Hardware

| Component | Specification |
|---|---|
| GPU 0 | NVIDIA Tesla P100-PCIE-16GB — compute capability 6.0, 16 269 MiB VRAM |
| GPU 1 | NVIDIA Tesla P40 — compute capability 6.1, 24 438 MiB VRAM |
| Total VRAM | 40 708 MiB |
| Architecture | Pascal (GP100 / GP102) |
| Provider | X-OR Cloud (low-profile GPU node) |

The node is deliberately heterogeneous: the P100 uses HBM2, the P40 uses GDDR5, and the two
differ in half-precision throughput. This is representative of budget self-hosted inference
nodes rather than homogeneous datacenter deployments.

### 2.2 Software

| Component | Value |
|---|---|
| Runtime | `llama.cpp` (`llama-bench`), CUDA backend |
| Build identifier | `unknown (0)` — build metadata not embedded in binary |
| Binary timestamp | 2026-08-15 |
| Model architecture (as reported by loader) | `qwen35` |
| Parameter count | 27.32 B |

### 2.3 Runtime configuration

All three runs used byte-identical flags apart from the model path:

```bash
llama-bench \
  -m <model>.gguf \
  -ngl 99 \
  --tensor-split 16/24 \
  -fa 1 \
  -r 3 \
  -o md
```

| Flag | Value | Meaning |
|---|---|---|
| `-ngl 99` | 99 | offload all transformer layers to GPU |
| `--tensor-split 16/24` | 16/24 | weight distribution proportional to VRAM capacity |
| `-fa 1` | enabled | FlashAttention kernel |
| `-r 3` | 3 | repetitions per measurement |

Two standard workloads were measured:

- **`pp512`** — *prompt processing*: prefill of a 512-token prompt. Compute-dominated;
  processes all tokens in parallel as dense matrix–matrix products.
- **`tg128`** — *token generation*: autoregressive decode of 128 tokens. Traditionally
  modelled as memory-bound; each token requires a full sweep over model weights.

### 2.4 Controls

- The production `llama-server` instance was stopped before benchmarking; both GPUs were
  verified at **0 MiB used** before the first run, eliminating VRAM contention and
  residual-allocation effects.
- Runs were executed sequentially, never concurrently.
- The server was restored to its original configuration after measurement.

### 2.5 A note on `--tensor-split` syntax

An initial run using comma-separated `--tensor-split 16,24` (the syntax accepted by
`llama-server`) was **discarded**. `llama-bench` parses commas as a *list of configurations
to sweep*, not as a single ratio, and therefore benchmarked two separate single-GPU
configurations. This produced a spurious result — 135.9 tok/s prefill and a decode standard
deviation of ±2.11 (≈22 % CV, versus ≈0.08 % in the corrected runs).

All reported figures use the slash-separated form `16/24`. This is documented because it is
a silent failure mode: the run completes successfully and emits plausible-looking numbers.

---

## 3. Derived Quantities

**Bits per weight.** For on-disk size $S$ (bytes) and parameter count $N$:

$$\mathrm{BPW} = \frac{8S}{N}$$

**Compression ratio** relative to an FP16 baseline:

$$C = \frac{16}{\mathrm{BPW}}$$

**Throughput density**, a size-normalised efficiency measure:

$$\eta = \frac{\text{throughput [tok/s]}}{S \text{ [GiB]}}$$

**Coefficient of variation**, quantifying run-to-run stability:

$$\mathrm{CV} = \frac{\sigma}{\mu} \times 100\%$$

---

## 4. Results

### 4.1 Primary measurements

| Quantization | Size (GiB) | BPW | Compression | `pp512` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---:|---:|---:|
| **UD-Q3_K_XL** | 12.51 | 3.933 | 4.07× | **189.39 ± 0.19** | **13.54 ± 0.01** |
| **Q4_K_M** | 15.92 | 5.006 | 3.20× | 188.90 ± 0.14 | 12.96 ± 0.01 |
| **UD-Q4_K_XL** | 16.68 | 5.245 | 3.05× | 187.34 ± 0.26 | 13.01 ± 0.01 |

Uncertainties are standard deviations over 3 repetitions.

### 4.2 Measurement stability

| Quantization | CV(`pp512`) | CV(`tg128`) |
|---|---:|---:|
| UD-Q3_K_XL | 0.100 % | 0.074 % |
| Q4_K_M | 0.074 % | 0.077 % |
| UD-Q4_K_XL | 0.139 % | 0.077 % |

All coefficients of variation are below 0.15 %, indicating that the observed
inter-quant differences — though small — exceed measurement noise by one to two
orders of magnitude.

### 4.3 Relative performance (baseline: UD-Q3_K_XL)

| Quantization | Δ size | Δ `pp512` | Δ `tg128` |
|---|---:|---:|---:|
| UD-Q3_K_XL | — | — | — |
| Q4_K_M | +27.3 % | −0.26 % | −4.28 % |
| UD-Q4_K_XL | +33.3 % | −1.08 % | −3.91 % |

### 4.4 Prefill throughput

```mermaid
xychart-beta
    title "Prefill throughput (pp512, tok/s) — higher is better"
    x-axis ["UD-Q3_K_XL", "Q4_K_M", "UD-Q4_K_XL"]
    y-axis "tokens / second" 180 --> 192
    bar [189.39, 188.90, 187.34]
```

### 4.5 Decode throughput

```mermaid
xychart-beta
    title "Decode throughput (tg128, tok/s) — higher is better"
    x-axis ["UD-Q3_K_XL", "Q4_K_M", "UD-Q4_K_XL"]
    y-axis "tokens / second" 12 --> 14
    bar [13.54, 12.96, 13.01]
```

### 4.6 Throughput density

```mermaid
xychart-beta
    title "Decode throughput per GiB (eta, tok/s/GiB)"
    x-axis ["UD-Q3_K_XL", "Q4_K_M", "UD-Q4_K_XL"]
    y-axis "tok/s per GiB" 0.7 --> 1.15
    bar [1.082, 0.814, 0.780]
```

| Quantization | $\eta_{\text{prefill}}$ | $\eta_{\text{decode}}$ |
|---|---:|---:|
| UD-Q3_K_XL | 15.14 | 1.082 |
| Q4_K_M | 11.87 | 0.814 |
| UD-Q4_K_XL | 11.23 | 0.780 |

---

## 5. Analysis

### 5.1 Prefill is compute-bound — as expected

Prefill throughput is effectively constant across all three quantizations
(189.39 → 187.34 tok/s, a 1.08 % spread over a 33.3 % size range).

This is the predicted behaviour. During prefill, weights are dequantized once and then
consumed by dense matrix–matrix products whose FLOP count depends only on architecture and
sequence length, not on the storage format. Quantization changes what is read from memory;
it does not change the arithmetic performed afterwards. Prefill is therefore
**insensitive to quantization level**, and the residual ~1 % decline with increasing size is
consistent with marginally higher dequantization overhead.

**Practical implication:** choosing a smaller quant to accelerate long-prompt ingestion is
ineffective on this class of hardware.

### 5.2 Decode is *not* bandwidth-bound — the central finding

The standard model of autoregressive decoding treats it as memory-bound. Each generated
token requires streaming the full weight set from VRAM, giving

$$t_{\text{token}} \approx \frac{S}{B_{\text{eff}}} \quad\Longrightarrow\quad
\text{tg} \approx \frac{B_{\text{eff}}}{S}$$

Under this model, throughput is **inversely proportional to model size**. Taking
UD-Q3_K_XL as the reference:

$$\text{tg}_{\text{pred}} = \text{tg}_{\text{ref}} \times \frac{S_{\text{ref}}}{S}$$

| Quantization | Predicted `tg128` | Measured `tg128` | Excess |
|---|---:|---:|---:|
| UD-Q3_K_XL (ref) | 13.54 | 13.54 | — |
| Q4_K_M | 10.64 | 12.96 | **+21.8 %** |
| UD-Q4_K_XL | 10.15 | 13.01 | **+28.2 %** |

Both larger quants outperform the bandwidth model by 22–28 %. The model is wrong here,
and consistently so.

Inverting the relation to solve for the *implied* effective bandwidth
$B_{\text{eff}} = S \times \text{tg}$ makes the inconsistency explicit:

| Quantization | Size (GB) | `tg128` | Implied $B_{\text{eff}}$ |
|---|---:|---:|---:|
| UD-Q3_K_XL | 13.43 | 13.54 | 181.9 GB/s |
| Q4_K_M | 17.09 | 12.96 | 221.5 GB/s |
| UD-Q4_K_XL | 17.91 | 13.01 | 233.0 GB/s |

If decoding were genuinely bandwidth-limited, $B_{\text{eff}}$ would be an approximately
constant hardware property. Instead it **rises monotonically with model size** — a 28 %
increase across the series. A quantity that scales with the workload is not a hardware
ceiling.

Furthermore, all implied values fall well below the vendor-published bandwidth of either
GPU (P100 HBM2 and P40 GDDR5 are both specified substantially higher). The memory subsystem
is not saturated.

**Interpretation.** Decode on this node is limited by *dequantization and kernel execution
cost*, not by weight streaming. Pascal-generation GPUs have limited fast half-precision
throughput, so per-block K-quant dequantization occupies a large share of the decode step.
That cost scales with block count, which is far less sensitive to bit-width than raw byte
volume — flattening the size/speed relationship. The 3-bit quant additionally pays a higher
per-byte unpacking cost, further eroding its theoretical advantage.

### 5.3 The Q4_K_M / UD-Q4_K_XL inversion

`UD-Q4_K_XL` is 4.8 % larger than `Q4_K_M` yet decodes marginally *faster*
(13.01 vs 12.96 tok/s, +0.39 %). With CV ≈ 0.077 % this ordering is outside measurement
noise, though the effect size is small.

This is consistent with §5.2: under a dequantization-bound regime, the mix of block types
and their kernel efficiency matters more than total size. A larger file that keeps more
tensors in a faster-to-unpack format can decode faster than a smaller, more aggressively
mixed one. We report this as an observation; isolating the mechanism would require
per-tensor profiling beyond the scope of this study.

### 5.4 Cost of the 3-bit quant

`UD-Q3_K_XL` saves **4.17 GiB (25 %)** of VRAM relative to `UD-Q4_K_XL` and returns
**+4.07 %** decode throughput — while dropping from 5.25 to 3.93 bits per weight.

The VRAM saving is real and may be decisive when it determines whether a model fits, or how
much context can be allocated. The *throughput* argument for 3-bit is weak on this hardware.
Since this study does not measure quality, and lower BPW is generally associated with
degradation, the 4 % speed gain should not be treated as free.

---

## 6. Conclusions

1. **Prefill throughput is independent of quantization level** (1.08 % spread across
   33.3 % size difference). Do not select a quant to speed up prompt ingestion.
2. **Decode throughput is far less size-sensitive than the bandwidth model predicts.**
   Larger quants beat roofline predictions by 22–28 %.
3. **This node is compute/dequantization-bound at decode, not bandwidth-bound.** Implied
   effective bandwidth rises with model size and stays well below hardware limits — both
   inconsistent with a bandwidth ceiling.
4. **The primary benefit of a smaller quant here is VRAM headroom, not speed.**
   `UD-Q3_K_XL` buys 25 % VRAM for ~4 % decode gain.
5. **Findings are hardware-specific.** On Ampere/Ada/Hopper GPUs with much higher FP16
   throughput, the dequantization bottleneck should recede and behaviour should move back
   toward the bandwidth-bound model. These conclusions should not be extrapolated across
   GPU generations.

---

## 7. Limitations

- **Throughput only.** No perplexity, benchmark accuracy, or output-quality measurement was
  performed. Any statement of the form "quant X is better" is out of scope for this data.
- **Single node, single configuration.** One `--tensor-split` ratio, one context length, one
  batch shape. No sweep over `-ngl`, split ratio, or FlashAttention on/off.
- **Fixed workload sizes.** `pp512` / `tg128` only. Behaviour at long context (this
  deployment serves 65 536 tokens) is not characterised; KV-cache pressure grows with
  context and may shift the bottleneck.
- **Three repetitions.** Sufficient given CV < 0.15 %, but a small sample.
- **Build metadata unavailable.** The binary reports `build: unknown (0)`, so the exact
  upstream commit is not recorded. This limits exact reproducibility.
- **Bandwidth figures are inferred, not instrumented.** $B_{\text{eff}}$ is derived
  arithmetically from size and throughput, not measured with profiling counters. It is used
  here as a consistency check on the bandwidth hypothesis, not as a measurement.
- **Single-stream measurement.** `llama-bench` measures one stream; the production server
  runs with `--parallel 4`. Concurrent-serving throughput is not characterised.

---

## 8. Reproduction

```bash
# For each quantization variant:
llama-bench \
  -m models/Qwen3.8-27B-UD-Q3_K_XL.gguf \
  -ngl 99 \
  --tensor-split 16/24 \
  -fa 1 \
  -r 3 \
  -o md
```

Ensure no other process holds GPU memory before running:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
```

Use slash-separated `--tensor-split` values — see [§2.5](#25-a-note-on---tensor-split-syntax).

---

## 9. Raw Data

```
| model                    | size      | params  | backend | ngl | fa | ts          | test  | t/s            |
| ------------------------ | --------: | ------: | ------- | --: | -: | ----------- | ----: | -------------: |
| qwen35 27B Q4_K - Small  | 12.51 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | pp512 | 189.39 ± 0.19  |
| qwen35 27B Q4_K - Small  | 12.51 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | tg128 |  13.54 ± 0.01  |
| qwen35 27B Q4_K - Medium | 15.92 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | pp512 | 188.90 ± 0.14  |
| qwen35 27B Q4_K - Medium | 15.92 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | tg128 |  12.96 ± 0.01  |
| qwen35 27B Q4_K - Small  | 16.68 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | pp512 | 187.34 ± 0.26  |
| qwen35 27B Q4_K - Small  | 16.68 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | tg128 |  13.01 ± 0.01  |
```

Note: the `model` column reflects the loader's inferred dominant block type and does not
distinguish `UD-Q3_K_XL` from `UD-Q4_K_XL` (both display as `Q4_K - Small`). Rows are
ordered as listed in §4.1; disambiguate by the `size` column.

---

## 10. Nomenclature caveat

Files are named `Qwen3.8-27B-*`, while the GGUF loader reports the architecture string
`qwen35`. This report uses the filename label as given and makes **no claim** about which
upstream release the checkpoint corresponds to. Readers should verify provenance against the
original model card before citing this work as characterising any specific published model.
