# ChromoFold: a visual guide to compressed-domain computing

**ChromoFold is a GPU-native engine for keeping information compressed, addressable, searchable and usable during computation, without fully decompressing it first.**

This guide explains the motivation, the mathematical machinery, the AI applications, the measured results and the limitations. It is a companion to the [README](../README.md), [concepts](CONCEPTS.md), [glossary](GLOSSARY.md) and [results](RESULTS.md), not a replacement for their authoritative technical detail.

## 1. Why does it exist?

Modern LLM inference is constrained by three resources:

- **Memory capacity:** how much information can reside on a GPU.
- **Memory bandwidth:** how quickly that information reaches its processing units.
- **Computational power:** how quickly those units process the information.

Model weights, the key/value (KV) cache, token streams and prompt caches consume VRAM. The KV cache stores contextual attention state and grows with context length; it is distinct from the sequence of token identifiers. In a memory-bound workload, additional arithmetic throughput alone does not solve memory pressure.

![Illustrative GPU memory bottleneck: weights, KV cache and buffers pass through limited bandwidth to waiting GPU compute units.](_assets/visual-guide/gpu-bottleneck.svg)

ChromoFold asks: **Can extra computation buy back scarce memory capacity and bandwidth?** This is the *compute-for-memory* principle ([P1](../specs/00-constitution.md)).

It is a trade, not a universal advantage. Extra decoding is useful only when the memory saved or the avoided memory traffic outweighs the cost of decoding, or when it enables a workload that would not otherwise fit.

## 2. How does it work?

A conventional decode-then-compute pipeline may decompress an entire tensor or sequence into an intermediate buffer before consuming it. ChromoFold's overlying design keeps a compact representation resident and decodes selected values inside the consuming kernel.

![Comparison of traditional decompression into a dense VRAM buffer and fused decoding directly inside the computation.](_assets/visual-guide/fused-decode.svg)

Conceptually (pseudocode, not the actual C API):

```cpp
// Decode-then-compute
auto data = decompress(compressedData);
auto result = compute(data);

// Fused decode-and-consume
for (auto index : requiredIndices) {
    auto value = decode_at(compressedData, index);
    consume(value);
}
```

Decoding values into registers and immediately consuming them avoids materializing a full decompressed global-memory buffer. For sparse consumers this also avoids decoding values that will never be used. For dense consumers it may merely exchange the buffer for repeated decode work.

**Lossless over a chosen precision:** if the input is already quantized to INT4, the entropy-coding layer preserves those INT4 symbols exactly. It does not restore precision lost during quantization. Bit-identical results refer to the stated benchmark reference, not automatically to an original FP32 model or end-to-end model quality.

This is the architectural distinction behind [P2–P5](../specs/00-constitution.md).

## 3. How can compressed information remain searchable?

ChromoFold combines established mathematical techniques into a GPU-native engine. Not every application uses every technique; the search index and numerical tensor codecs are distinct paths.

| Technology | Purpose |
|---|---|
| Burrows–Wheeler transform (BWT) | Reorganizes symbols reversibly to expose context-related compressible structure |
| Wavelet matrix | Represents symbols in navigable binary layers |
| RRR encoding | Compresses bitvectors while supporting rank and access |
| FM-index | Counts and locates exact patterns without reconstructing the corpus |
| Block Huffman | Encodes symbols according to frequency; useful for independent blocks |
| Block rANS | Entropy-codes independent blocks; close to the entropy limit in suitable distributions |
| Reference-delta encoding | Stores a shared reference and differences between similar sequences |
| CUDA kernel fusion | Decodes and consumes values within one operation |

![The searchable token index is constructed from tokens through the BWT, wavelet matrix and RRR bitvectors.](_assets/visual-guide/search-pipeline.svg)

### 3.1 Wavelet matrix: navigate information

Suppose a toy alphabet uses two-bit identifiers: A=00, B=01, C=10, D=11. A wavelet matrix represents those bits in levels, stably partitioning the current symbol order by each level's bit before constructing the next level.

![A six-symbol wavelet matrix example with first and second bit layers and stable-partition connections.](_assets/visual-guide/wavelet-matrix.svg)

A rank operation counts symbols before a position. Rank over the bit layers maps a position or interval into the next level, so access and symbol rank can be computed without scanning the entire represented sequence. For an alphabet of size σ, a wavelet traversal uses roughly log₂(σ) levels.

When indexing a BWT, wavelet access reads symbols in the BWT representation; it is not by itself random access to the original token sequence.

### 3.2 RRR: compress the navigable layers

RRR encodes fixed-size bit blocks using their **class** (the number of set bits) and **offset** (the arrangement among all blocks in that class).

![A 15-bit block with one set bit can be represented by a class of one and an arrangement offset.](_assets/visual-guide/rrr-block.svg)

A 15-bit block with one set bit has only 15 possible arrangements. Four bits identify the class and four bits identify the arrangement in this illustrative encoding: eight bits rather than 15, before directory overhead.

All-zero blocks need no offset bits; balanced blocks can be more expensive. Compression therefore depends on the bit distribution and metadata. A two-level directory of sampled rank and bit offsets lets a CUDA thread jump near a target and decode only a small local block, rather than reconstructing an entire bitvector.

See the actual implementation in [rrr_wavelet_device.cuh](../include/chromofold/detail/rrr_wavelet_device.cuh).

### 3.3 FM-index: search without scanning the entire corpus

The FM-index uses rank on the transformed sequence, together with a cumulative symbol-count table. Backward search consumes a pattern from right to left and repeatedly narrows the interval of suffixes that match:

```text
Corpus:  A B C A B D A B C
Pattern: A B C

count()  → 2
locate() → [0, 6]   (zero-based positions)
```

For each symbol c, the matching interval [lo, hi) is updated as:

```text
lo = C[c] + rank(c, lo)
hi = C[c] + rank(c, hi)
```

Here C[c] is the count of symbols lexicographically preceding c. The final interval length is the number of matches. Locating matches uses LF-walks to sampled suffix-array positions.

Counting depends mainly on pattern length and the cost of rank operations instead of scanning all n tokens. Locating every match also depends on how many occurrences exist and the sampling rate. The index still scales with corpus size; this is not a claim that arbitrary computation becomes sublinear or constant-space.

The CUDA [search kernel](../src/cuda/fm_search.cu) processes one pattern per thread and parallelizes across patterns; locate parallelizes across occurrences.

These techniques are also used in genomics. ChromoFold borrows their compact sequence-search machinery rather than modeling physical DNA folding.

## 4. Why is this useful for AI?

### 4.1 Speculative decoding and prompt lookup

Suppose a model previously encountered:

```text
Kubernetes provides a mechanism for container orchestration.
```

If its current generation ends with “Kubernetes provides a mechanism for”, an index can find previous occurrences and propose “container orchestration.” The target LLM must verify the draft. A repeated pattern is not evidence that the prediction is correct.

![Speculative decoding pipeline: current context, FM-index, proposed tokens, verification by the target LLM, then accept or correct.](_assets/visual-guide/speculative-draft.svg)

A compressed FM-index can serve many n-gram lengths with one index rather than requiring a separate fixed-order hash map for each length. The prototype derived next-token predictions from count/locate and the continuation tokens in a corpus. Its predictions matched the uncompressed n-gram baseline in the reported demonstration; it did **not** establish a complete end-to-end LLM speedup.

For 200,000 tokens (vocabulary 64), the [spec-draft demonstration](SEARCHABLE_WORKLOADS.md) reported:

| Context length | Draft hit rate (FM = hash) | FM-index (one index for any length) | Hash baseline: minimum to full histogram |
|---:|---:|---:|---:|
| 2 | 60.1% | 215 KB | 12 KB–1.0 MB |
| 4 | 57.8% | 215 KB | 185 KB–9.5 MB |
| 8 | 52.9% | 215 KB | 1.1 MB–33 MB |

A small fixed-order hash can be smaller and simpler. At order 8 the reported index is about 5× smaller than even the compact argmax-only hash baseline. These are footprint and prediction-parity results, not throughput or overall model-accuracy claims.

### 4.2 Prompt and conversation deduplication

AI agents often share system prompts, documentation or conversation prefixes. A reference-delta representation can store one base sequence and small corrections for each similar sequence.

![Five independently stored sequences compared with one shared base and five small differences.](_assets/visual-guide/reference-delta.svg)

The synthetic benchmark of 256 near-identical requests reported 25× less memory than separate copies. The benefit diminishes for long unique suffixes or unrelated data; sparse deltas themselves carry overhead. See [M8 in the results](RESULTS.md).

### 4.3 Long-context retrieval and agent systems

A GPU-resident token corpus can support exact searches for previous instructions, repeated code fragments, document passages and other token patterns.

This can complement semantic retrieval and vector-based RAG, particularly if many exact searches must run over a large resident corpus. It is not a substitute for semantic search, a model's contextual attention state or the KV cache. A constantly growing corpus also needs an index-update strategy: index build is a separate operation from query (see P9).

### 4.4 Weight and KV-cache compression

ChromoFold also investigates losslessly encoding quantized tensors and decoding inside matrix multiplication or attention. This can lower the memory footprint of the operand. Whether it is faster depends on decode overhead, tensor shape, hardware, reuse and the available optimized baseline.

The more recent measurements below substantially qualify the initial results.

## 5. What has actually been measured?

Selected engine results documented on an RTX 2080 Ti (CUDA 12.6) unless otherwise stated:

| Experiment | Reported result | Scope |
|---|---|---|
| Compressed FM-index | 5.5× smaller than a plain suffix array | Two million tokens, vocabulary 64; equivalent count/locate capability |
| Sparse gather | 17.8× faster | 0.1% of positions accessed vs full decompression |
| Shared-sequence storage | 25× less memory | 256 near-identical requests (synthetic) |
| GPU suffix-array construction | 21–23× faster | At two million tokens vs the tested CPU builder |
| Fused KV attention | 7.7–8.3× smaller KV storage | Controlled dense-reference benchmarks, not vs modern quantized KV |
| FM count kernel | About 19 million pattern searches/s | Kernel benchmark; not an end-to-end application or low-latency claim |

![A plain suffix array occupies 8 MB, packed raw tokens 1.5 MB, and the ChromoFold searchable FM-index 1.45 MB in the reported two-million-token benchmark.](_assets/visual-guide/search-footprint.svg)

The raw bit-packed corpus is approximately as compact as the searchable index in this example, but lacks equivalent indexed count and locate operations. A separate index-footprint sweep reported about 6.8 bits/token at one million tokens (about 13% above the six-bit packed baseline). The honest advantage is **searchability near the packed-raw footprint**, not universal superiority in raw compression. Real LLM vocabulary sizes and data distributions differ from this toy alphabet.

The sovereign-os search benchmark is another workload: for a one-million-token corpus and 4096 queries per batch, it reported 1.8M GPU vs 0.73M CPU patterns/s. The CPU wins for small corpora and interactive single queries. The roughly 1.2–1.8 ms device-native latency floor on the tested GPU is mostly kernel work (RRR rank decoding), not host transfer. The 19M kernel figure above should not be conflated with this integration throughput.

Sources: [Results](RESULTS.md), [searchable workloads](SEARCHABLE_WORKLOADS.md) and [sovereign integration](SOVEREIGN_SEARCH_INTEGRATION.md). The project verifies benchmark outputs bit-for-bit against their reference before reporting performance.

## 6. What did the negative results teach us?

M22 examined real GLM-5.2 MoE expert data and tested expert-shaped kernels on an RTX PRO 6000 Blackwell. Its findings are important counterweights to the earlier synthetic experiments.

| Experiment | Finding |
|---|---|
| Lossless compression over existing INT4 weights | Approximately 1.35× on sampled real weights |
| Fused matrix multiplication at expert shapes | Slower at every tested batch size than the dense benchmark reference |
| Against the consuming fixed-width INT4 matvec | 33× slower per weight at batch 1 in the tested case |
| Grouped delta across trained experts | No meaningful improvement (0.99× over independent coding) |
| Fused numerical correctness | Bit-identical to the stated dense reference |

Fixed-width INT4 values can be extracted in parallel with simple shift-and-mask operations (illustrative):

```cpp
value = (packed >> shift) & 0x0F;
```

A variable-length Huffman stream requires locating and walking compressed codes. That cost can dominate at low arithmetic intensity. Trained experts also specialize and the tested bank did not exhibit the aligned correlation assumed in synthetic grouped-delta fixtures.

The earlier **10.6× weight footprint reduction was relative to FP32**, not an already INT4 checkpoint. The remaining lossless compression over INT4 is only about 1.35× on the measured weights; the two ratios must not be multiplied together.

Likewise, the pinned llama.cpp baseline already supports quantized KV and fused decode inside attention. Reimplementing that alone is unlikely to provide a meaningful capacity advantage over the existing quantized path. Indexed search is the more distinctive direction, and it operates on a different representation from the attention state.

Sources: [M22 real expert bank measurement](m22-real-expert-bank-measurement.md) and [KV backend findings](../integrations/llama.cpp/runtime/KV_BACKEND_FINDINGS.md).

## 7. What does it mean for a GPU memory budget?

Consider an illustrative 32 GB GPU, e.g. an RTX 5090, with 20 GB quantized weights, 8 GB KV and 2 GB other allocations. If the weight payload could be compressed by an additional 1.35×, while all other allocations stayed fixed:

![Illustrative VRAM budget: 30 GB total without a fold versus 24.81 GB at a 1.35x weight fold, recovering 5.19 GB.](_assets/visual-guide/vram-example.svg)

| Allocation | Conventional | Illustratively folded |
|---|---:|---:|
| Quantized weights | 20 GB | 14.81 GB |
| KV cache | 8 GB | 8 GB |
| Other | 2 GB | 2 GB |
| Total | 30 GB | 24.81 GB |
| Free VRAM | 2 GB | 7.19 GB |

The general formula is:

```text
folded_total = weights / fold_ratio + KV + other
recovered    = weights - weights / fold_ratio
```

This is a capacity illustration, not an RTX 5090 measurement or an inference-speed prediction. It excludes codec metadata, workspace changes and other runtime overhead; the 1.35× ratio is an illustrative assumption drawn from the M22 sample and is not universal. The result can be meaningful if it crosses a memory threshold that avoids CPU or disk offloading, even if decoding itself is more expensive. A runnable deployment must establish the actual workload trade-off.

## 8. How does it fit into sovereign-os?

The search integration uses a stable C ABI exposed by a shared library, with a Rust FFI wrapper on the consumer side:

![Sovereign-os calls a safe Rust interface, native FFI, libchromofold.so, C++/CUDA and the GPU-resident compressed index.](_assets/visual-guide/sovereign-integration.svg)

The [integration report](SOVEREIGN_SEARCH_INTEGRATION.md) documents GPU-verified count/locate primitives, a hardware smoke test across the Rust-to-C shared-library boundary, and agreement between the CPU and GPU search backends and the oracle. The GPU backend is opt-in in the documented setup. The device-native API supports caller-owned GPU buffers on a CUDA stream; a separate host-pointer bridge handles host transfers for native consumers.

Broader llama.cpp serving integration and release qualification are separate from that verified search path. [INTEGRATION.md](INTEGRATION.md) records the CPU contract tests and describes the hardware evidence required for an RC1 PASS; those tests alone do not establish production-ready inference or an end-to-end capacity/latency win.

## 9. How should the project be understood?

| Direction | Assessment supported by current repository evidence |
|---|---|
| General-purpose AI compression | Competitive landscape; limited incremental advantage against optimized quantized kernels |
| GPU-resident compressed searchable structures | Strongest demonstrated capability, particularly for large corpora and batched queries |
| General compressed-domain computing | Broader research ambition; workload-specific validation still required |

The underlying mathematical algorithms are established. The engineering contribution is their assembly into a device-native substrate, with fused computation, succinct indexes, a native ABI, and measurement against honest baselines.

ChromoFold does not merely ask how to use fewer bytes to store information. It asks:

> How can information remain compressed, navigable and usable throughout its computational lifecycle?

The most defensible positioning is a **GPU-native compressed-domain computing and information retrieval engine**. Exact search at scale is the strongest demonstrated direction; the broader inference and compressed-compute potential remains an open research question.

## Further reading

- [Project constitution](../specs/00-constitution.md) — compute-for-memory, correctness and decisive workload proof.
- [Concepts](CONCEPTS.md) and [glossary](GLOSSARY.md) — mechanisms and terminology.
- [Results](RESULTS.md) — measured successes and failures.
- [Searchable workloads](SEARCHABLE_WORKLOADS.md) — the compressed search use cases and sampling trade-off.
- [M22](m22-real-expert-bank-measurement.md) — real-weight and expert-shape measurements.
- [Sovereign-os integration](SOVEREIGN_SEARCH_INTEGRATION.md) and [runtime integration](INTEGRATION.md) — integration status and qualification.

The diagrams in this guide are illustrative vector graphics; only explicitly attributed measurements are benchmark results. The guide summarizes repository-reported evidence and does not independently reproduce the hardware tests.
