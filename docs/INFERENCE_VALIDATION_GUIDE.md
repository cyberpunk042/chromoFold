# ChromoFold in real inference: optimization strategy and validation plan

**Research and integration proposal — not a claim that Stock vLLM/llama.cpp or a production ChromoFold backend already delivers additional tokens/s.** This guide complements the [visual guide](VISUAL_GUIDE.md), [searchable workloads](SEARCHABLE_WORKLOADS.md), [engine measurements](RESULTS.md), and [constitution](../specs/00-constitution.md).

For a command-by-command lab, including expected correctness markers, a native C client, GPU-specific setup and real inference baseline collection, follow the [hands-on tutorial](TUTORIAL.md).

## 1. The conclusion: complementary optimization layers

A model architecture determines what computations are necessary. Its numerical representation determines how parameters and activations are stored and consumed. The inference runtime schedules those operations. ChromoFold can integrate with the runtime to change the representation, placement, searchability and reuse of information.

![Model architecture, numerical format and runtime with an optional ChromoFold optimization component.](_assets/inference-guide/optimization-layers.svg)

There are two distinct paths to a workload gain:

1. **Move or store less information:** lossless compression, deduplication and selective decode may recover memory capacity or reduce transfers.
2. **Do less expensive work:** speculative proposals and reuse may reduce the number of sequential target-model decode steps or redundant computation.

Neither path is guaranteed to be faster. More compute can be the price of memory saved, and some workloads are already compute-bound. The project's P10 criterion is a real workload win, not an isolated compression ratio.

### 1.1 Bonsai 2.5 vs NVFP4 vs ChromoFold

| Capability | Bonsai 2.5 | NVIDIA NVFP4 | ChromoFold |
|---|---|---|---|
| Numerical representation | Ternary weights | Four-bit floating point with block scales | Lossless coding/indexing over chosen input |
| Native numerical fast path | Model/runtime-specific ternary kernels | Blackwell Tensor Cores with compatible W4A4 kernels | Must preserve compatible consumer layout or measure decode penalty |
| Exact compressed token search | Not a numerical-format capability | Not a numerical-format capability | Implemented FM-index |
| Reference-delta storage | Not a format capability | Not a format capability | Demonstrated on similar sequences |
| Avoid sequential inference steps | Not inherent to ternary weights | Not inherent to FP4 | Proposed speculative integration; target must verify |
| Requires training changes | Model-specific training/quantization | PTQ or quantization-aware training | Not for lossless encoding |

### 1.2 Bonsai 2.5: very small numerical payload

Bonsai's language-model weights take values in {-1, 0, +1}. Its developer reports about 1.7 bits per weight and a 5.93 GB footprint for Bonsai 2.5 27B versus roughly 54 GB at FP16 ([PrismML model introduction](https://docs.prismml.com/get-started/introduction)).

![PrismML reports approximately 54 GB for FP16 versus 5.93 GB for Bonsai 2.5 27B.](_assets/inference-guide/bonsai-footprint.svg)

The entropy of three equally probable values is log₂(3) ≈ 1.585 bits/symbol. This is not a lower bound for arbitrary skewed/correlated ternary tensors; it is the uniform-alphabet reference. Actual entropy, block/tile alignment, scales and metadata determine possible savings. Already-efficient packed ternary weights leave little room for generic additional coding unless the measured distribution offers exploitable structure.

Do not assume a compression ratio from another model transfers to Bonsai. Preserve its optimized ternary kernels. The strongest first candidate is **compressed token memory or speculative decoding**, independent of its weight representation. Verify the specific GGUF/model variant and runtime support before benchmarking.

### 1.3 Qwen4 and NVIDIA NVFP4: native compute matters

[NVIDIA NVFP4 / vLLM compression schemes](https://docs.vllm.ai/projects/llm-compressor/en/stable/guides/compression_schemes/) describe a four-bit floating-point format with global and local group-of-16 scaling, intended for native Blackwell FP4 weight and activation operations. It is not equivalent to INT4 or every GGUF four-bit format.

The [NVIDIA Qwen4-35B-A3B-NVFP4 checkpoint model card](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) reports a 46.88 GB mixed-precision checkpoint versus 113.65 GB at BF16: routed experts are NVFP4, its large n-gram embedding table is FP8, and remaining floating-point weights are BF16. These are checkpoint figures, not total VRAM requirements. Its model-internal n-gram embeddings are also not the same as an external speculative token-corpus index.

A variable-length entropy stream cannot be passed unmodified to a native FP4 matrix engine. It must be reconstructed in the compatible layout, including scales and padding. On a memory-resident hot path the decode could cost more than it saves. The [M22 negative real-weight study](m22-real-expert-bank-measurement.md) found ~1.35× lossless compression of sampled **INT4** weights but a 33× slowdown per weight for the tested low-batch fused path relative to optimized fixed-width INT4 matvec. It did not measure Bonsai or NVFP4 and must not be extrapolated as their ratio or slowdown.

The right first approach is to leave the native NVFP4 kernels untouched and use ChromoFold for information retrieval/reuse. Test weight compression separately as an offload/residency experiment.

## 2. Where additional hardware utilization could come from

### 2.1 Hierarchical memory (research lane)

![Native GPU hot tier, compressed system RAM warm tier, and NVMe cold tier.](_assets/inference-guide/memory-tiers.svg)

For a large MoE checkpoint, keep hot expert tensors in their native device layout. Explore losslessly storing colder blocks in RAM or on NVMe, prefetching selected experts, and transferring compressed blocks over PCIe before reconstruction into bounded native-layout tiles where that wins.

A simple serial staging model is:

```text
native_transfer_time    = native_bytes / effective_bandwidth
compressed_staging_time = compressed_bytes / effective_bandwidth + decode_time
```

The real pipeline may overlap transfer, decode and compute. Include metadata, allocation, prefetch misses, staging-buffer memory and synchronization. Compression should be selected only if it improves end-to-end latency, or if a demonstrable capacity threshold is crossed without violating the latency objective. Non-resident blocks are not free computation, and model-specific expert routing is needed. If staging materializes temporary native-layout blocks outside the consumer, document this as an explicit tier-boundary research path and check it against P3; do not quietly reinterpret the fused hot-path contract.

### 2.2 CPU/GPU cooperation: compressed token proposals

![A search backend proposes continuations, the target verifies them, and committed tokens update the index.](_assets/inference-guide/speculative-cooperation.svg)

A speculative proposer searches the current context or a permissioned historical corpus for matching suffixes; it returns a bounded candidate continuation. The target model verifies the candidates using the runtime's own speculative acceptance and correction logic. The index never decides final tokens independently. CPU search can run alongside GPU inference, or a GPU index can serve large batches if its overhead is amortized.

Token identifiers are tokenizer-specific; never share raw token IDs across incompatible tokenizers or model revisions. Isolate tenant data and prevent one request from retrieving another tenant's private historical tokens. Define data retention/eviction and use only committed past tokens, with explicit request/document boundaries.

Speculation can be effective in recurring agent loops, code editing, repeated commands and structured output. It may lose on novel, high-entropy text or at high concurrency when verification consumes already-saturated compute.

![Illustrative 100 tok/s baseline versus 222 tok/s under an assumed 4 committed tokens per 1.8x ordinary-step cost.](_assets/inference-guide/speculation-example.svg)

```text
speedup ≈ committed_tokens_per_target_step / relative_total_step_cost
```

For example, four committed tokens for 1.8× the ordinary one-token step gives 2.22× theoretically, or 222 tok/s from a 100 tok/s baseline. The cost must include proposal, verification, scheduling, synchronization and any discarded work. The example is not an engine benchmark or a measured speedup.

Importantly, modern [vLLM suffix decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/suffix/) already supports GPU-resident cross-request corpora and longest-match draft proposals. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) has multiple n-gram modes. These are the competitors to beat. The proposed differentiation is large searchable corpora at low footprint, not the existence of speculative decoding itself. vLLM [automatic prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) already reuses compatible prefix KV blocks; token index search is not equivalent to arbitrary KV reuse.

### 2.3 Heterogeneous workstation example

![Example placement across RTX PRO 6000 Blackwell, RTX 5090, RTX 4090 and CPU/RAM.](_assets/inference-guide/heterogeneous-workstation.svg)

Illustrative options for a workstation with a 96 GB RTX PRO 6000 Blackwell, 32 GB RTX 5090 and 24 GB RTX 4090: use the PRO 6000 for the large target checkpoint, Blackwell FP4 where supported on the PRO/5090, the 4090 for independent compatible workloads, and CPU/RAM for search, index construction or colder storage. Verify actual installed devices first.

152 GB aggregate VRAM is **not** one 152 GB allocation; communication, device topology, runtime support and model partitioning matter. The 4090 is Ada, not native Blackwell FP4. If a proposed CPU backend does not yet exist in ChromoFold, reuse sovereign-os's CPU-native FmIndex or implement an explicit C++ CPU reference; the host-pointer GPU ABI is not a CPU implementation.

### 2.4 Suggested priorities

| Lane | Potential benefit | Priority and status |
|---|---|---|
| Speculative draft integration | More committed tokens per target step | First experiment; engine demo exists, runtime integration missing |
| Large searchable token memory | Lower index footprint, variable-length match capability | First experiment; verified search ABI |
| Hierarchical MoE storage | Fit more experts locally / reduce transfer | Follow-on research; preserve native kernels |
| KV/prefix reuse | More concurrency, less prefill recomputation | Only if advantage over existing prefix/quantized cache is demonstrated |
| Direct entropy-coded numerical GEMM | Additional lossless compression | Low priority after M22; no general speedup demonstrated |

## 3. Put it in place: staged implementation

![Five validation gates, from synthetic engine tests to a real deployment workload.](_assets/inference-guide/validation-gates.svg)

### Stage 0 — verify the existing engine (runnable now)

Use a Linux CUDA environment (WSL2 is valid if the driver, toolkit and access to the intended physical GPU work). Run on one GPU first to isolate effects. For Blackwell consumer/workstation GPUs select sm_120; for RTX 4090 select sm_89; the project defaults to sm_75 for its reference RTX 2080 Ti. Use a compatible toolkit and a fresh build when architecture changes. Select the intended GPU by UUID or index based on nvidia-smi; the example uses one visible device.

```bash
git clone https://github.com/cyberpunk042/chromoFold.git
cd chromoFold
git rev-parse HEAD
nvidia-smi -L
nvidia-smi
nvcc --version

# Example: choose a Blackwell GPU; replace 0 with the correct index or UUID.
export CUDA_VISIBLE_DEVICES=0
ARCH=sm_120

make clean
make -C packaging clean
make ARCH="$ARCH" build-index
make ARCH="$ARCH" spec-draft
make -C packaging ARCH="$ARCH" lib conformance functional functional-host functional-device
```

Inspect the actual output and exit codes; the native builder / spec-draft target do not require Warp/Python fixture regeneration. These verify search engine and ABI capability on that hardware, not target-model performance. Library: `packaging/build/libchromofold.so`. ABI: [chromofold_search.h](../include/chromofold/chromofold_search.h). The GPU host convenience API loads a .cffm index once, then maps host queries and results across the device boundary; the device-native async API accepts resident buffers and a stream. Record the hardware and commit alongside outputs.

### Stage 1 — real token corpus support (first code change, not already available)

The current [native builder](../tools/build_index.cpp) generates a deterministic synthetic corpus, and `--dump-tokens` exports it; there is no external token-input flag in that implementation. `make spec-draft` builds a 200k-token synthetic corpus with a vocabulary of 64. A real model's vocabulary and distribution will differ.

Add an opt-in external token-file input to the builder (proposed name `--input-tokens`; **not an existing CLI flag**), preserving the current synthetic mode. Define the binary schema (e.g. little-endian uint64 length plus validated int32 token IDs, consistent with the existing generated .toks payload), vocabulary bounds, real model/tokenizer identity, separator/sentinel handling and input size limits. Test malformed input, non-contiguous token IDs, reserved IDs, empty records and document boundaries. Reuse the established suffix-array/BWT/RRR/FM builder and CPU oracle. Record both raw corpus and serialized/resident index costs.

For the first experiment pre-index a frozen, permissioned corpus of past code/agent traces or clean synthetic prompts **before** selecting held-out requests. No indexing of held-out completions or future tokens, nor patterns that cross document/tenant boundaries. Query token sequences must use the target tokenizer and the index's explicit sentinel mapping (the current demo adds one to raw tokens).

**Important: strengthen the existing draft demo before using it as real-model evidence.** The current [spec_draft_demo.cu](../tests/spec_draft_demo.cu) is a useful synthetic demonstration but:

- It excludes only the query's own occurrence; despite the label "prior", its source does not filter out all later occurrences. Future/self-data leakage must be excluded using a frozen historical corpus or a strict timestamp/position cutoff.
- Its hash packs L tokens into uint64 using multiplication by vocabulary size; realistic vocabularies and larger L can overflow and collide. Replace with a collision-safe key or confirm actual sequence equality.
- The full-vocabulary histogram for every n-gram is not a fair scalable baseline for real vocabularies; compare against the runtime's native sparse representation and account for overhead.
- Its aggregate hit-rate comparison is not a per-query equality assertion, and the FM and hash tie-break policies may differ. Specify deterministic tie-breaks, test per-query candidate equality plus coverage, and extend brute-force parity to meaningful held-out cases.
- It keeps the source token corpus on the host to read continuations and uses host round-trips, so the FM-index footprint alone excludes the source corpus and scratch buffers. Count peak host+GPU footprint of the complete proposer and report build time and rebuild peak separately.

These are validation requirements, not reasons to discard the compressed search engine or claims of a new performance result.

### Stage 2 — shadow proposer, before modifying generation

Implement a small independent C++ proposer library/harness consuming the public C ABI. Initially use a frozen index; add chunked/append or eviction semantics later. Interface sketch (proposed, not exported):

```text
load(corpus, tokenizer_identity)
propose(committed_context, max_draft, deadline) -> candidate_tokens
observe(committed_tokens)                        # future update capability
stats() -> coverage, latency, index_bytes, scratch_bytes
```

Algorithm:

1. Try bounded suffix lengths of already committed tokens (e.g. 4–16; sweep).
2. Use `cf_fm_host_ranges` / `cf_fm_host_locate` for initial GPU ABI integration, or a real CPU FmIndex from sovereign-os.
3. Limit occurrences, skip unusable/boundary-crossing matches; choose deterministic frequency-based continuation, stopping at EOS or a boundary.
4. Return a deadline-limited draft (e.g. up to 4 or 8 tokens); no match means no draft. An engine error is a separate observable status, never a successful empty draft.
5. Record predictions against a frozen ordinary greedy target output: per-position matches / longest matching prefix, coverage, p50/p95/p99 proposer latency, corpus size, build cost and total memory.

The existing demo is one-token argmax and not an exported `cf_predict`. Multi-token proposals, continuous lifecycle, scheduling and native target verification are new work. A GPU host ABI is a GPU backend, even when queried from CPU code. Use the native async API only after confirming the hot-path costs; the [existing integration measurements](SOVEREIGN_SEARCH_INTEGRATION.md) show ~1–2 ms kernel-bound latency on the reference GPU, not a free query.

### Stage 3 — narrow runtime integration

Start with **llama.cpp + a compatible Bonsai GGUF** for a local native integration, or **vLLM + a supported Qwen4 NVFP4 checkpoint** if that is the target serving environment. Pin the actual upstream commit/version before patching. Check the runtime's model support; an NVFP4 Hugging Face checkpoint is not automatically a GGUF.

Do not start by extending the existing llama.cpp KV adapter: it is a different feature. Its [README](../integrations/llama.cpp/README.md) describes a version-sensitive adapter and requires real runtime qualification. The existing search integration in sovereign-os is real; neither it nor the KV adapter automatically adds speculative decoding to stock runtimes.

Proposed seam for the first patch:

- Add one opt-in ChromoFold proposer behind the runtime's existing speculative interface (no existing `--spec-type chromofold` or `--speculative-config method=chromofold` should be assumed).
- Initialize index/model-tokenizer identity once; expose no-draft, deadline-expired, unsupported and error states.
- Feed only committed token IDs into the proposer and pass its candidates to the runtime's native target verifier; do not bypass validation or modify logits.
- Allow the runtime to manage KV rollback, sequence positions, streaming and rejection. Keep default behavior unchanged.
- Expose proposal time, verification time, accepted/proposed tokens, fallback/error counts and per-backend identity. Abstention on no match is normal; unsupported storage/model and silent fallback are not a successful ChromoFold benchmark.
- Compare CPU-native vs GPU-host ABI and GPU-device-native when feasible. In-process integration avoids a per-token HTTP round trip. Reuse pinned memory, avoid unnecessary sync, and batch searches only if measured latency permits.

For vLLM, use the release's actual proposer/scheduler interface and keep existing CUDA graphs or explicitly measure the cost of their loss. Its native suffix mode is a strong control, not a feature to reimplement without evidence. A vLLM integration is proposed; no in-tree vLLM adapter is claimed.

## 4. Validate its impact: establish controls before the patch

### 4.1 llama.cpp baseline (runnable now on a compatible model/runtime)

On a pinned llama.cpp revision containing the documented speculative modes and SPEED-Bench client, check `llama-server --help`. Start the same model with exactly one mode at a time; keep all other flags constant. Use the GPU and FAST attention settings supported by the model. Run the servers sequentially, not concurrently on the same card.

```bash
# Shell 1: plain baseline; substitute the actual path and GPU selection.
llama-server -m /path/to/bonsai.gguf -c 8192 -ngl 99 --np 1 \
  --host 127.0.0.1 --port 9931 --jinja --spec-type none

# Restart with identical flags for the native control:
llama-server -m /path/to/bonsai.gguf -c 8192 -ngl 99 --np 1 \
  --host 127.0.0.1 --port 9931 --jinja --spec-type ngram-mod
```

From the pinned llama.cpp checkout, install the benchmark client's requirements in a virtual environment and run:

```bash
python -m pip install -r tools/server/bench/speed-bench/requirements.txt

python tools/server/bench/speed-bench/speed_bench.py \
  --url localhost:9931 --bench qualitative --category coding \
  --osl 1024 --concurrency 1 --output baseline.json

# Restart server with ngram-mod first.
python tools/server/bench/speed-bench/speed_bench.py \
  --url localhost:9931 --bench qualitative --category coding \
  --osl 1024 --concurrency 1 --output native.json

python tools/server/bench/speed-bench/speed_bench_compare.py \
  --baseline baseline.json --speculative native.json
```

These are documented upstream [server benchmark commands](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/speed-bench/README.md). If a pinned build lacks a flag or client, select a supported equivalent and record the version. Repeat the very same benchmark with the patched runtime only after Stage 3. For strict correctness, verify actual generated token sequences at temperature 0 (greedy) separately from aggregate timings; avoid synthetic acceptance flags.

### 4.2 vLLM control with Qwen4 NVFP4 (runnable with a supporting release)

The NVIDIA model card requires Qwen4 and ModelOpt mixed-precision support. First verify checkpoint weights plus KV, activations and workspace fit the chosen GPU; a 96 GB card is a reasonable starting point, not a fit guarantee. Use one supported target configuration throughout. Set an intentionally conservative context initially and check the logs for the selected native compute backend.

```bash
MODEL=nvidia/Qwen4-35B-A3B-NVFP4

# Server A: baseline.
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 8192

# Stop A, then run Server B: native suffix control (supported releases only).
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --speculative-config '{"method":"suffix","num_speculative_tokens":4}'
```

The exact server may require model-specific flags matching its model card and pinned version. If the suffix mode is not compatible with that architecture/attention backend, record unsupported and test the strongest supported n-gram mode. Do not silently compare dissimilar models, quantization, context, sampling or GPU allocation. An existing MTP draft head is also a relevant strong baseline if available.

Client smoke test, **not evidence of a repetition-based speedup** (random inputs are deliberately not a favorable suffix workload):

```bash
# Run for each server, changing the label only.
vllm bench serve --backend openai --endpoint /v1/completions \
  --port 8000 --model "$MODEL" --dataset-name random \
  --random-input-len 1024 --random-output-len 256 \
  --num-prompts 50 --max-concurrency 1 --request-rate inf \
  --seed 42 --save-result --label base-random
```

Then repeat with identical held-out coding/agentic traces, repeated system prompts, and low/high-entropy tasks using the [supported benchmark datasets/client options](https://docs.vllm.ai/en/stable/cli/bench/serve/). Keep datasets and tokenizers fixed, and save full results. Use the runtime's native speculative metrics, not guessed acceptance from overall request throughput.

### 4.3 The experiment matrix

Within each **same checkpoint + runtime + hardware** combination:

| ID | Proposer | Status |
|---|---|---|
| A | None (standard generation) | Existing |
| B | Strongest native n-gram/suffix/MTP control, with same permitted history and candidate budget when comparable | Existing where supported |
| C | ChromoFold CPU-native search | Requires Stage 1–3 integration |
| D | ChromoFold GPU search | Requires Stage 1–3 integration |
| E | ChromoFold GPU device-native batches | Optional follow-on after C/D profiling |

Separate same-history comparisons (mechanism cost) from capacity-limit comparisons (max corpus each fits under same memory budget). Test LLM generation independently for each model; different tokenizers, output lengths and model architectures should not be conflated into a relative speedup.

Start at a single active request, 1k input / 256 output tokens, 4 draft tokens, a frozen 50k historical corpus, then expand one dimension at a time: corpus 200k / 1M / 5M, context 1k / 8k / 32k where supported, concurrency 1 / 4 / 16 / 64, draft length 4 / 8. Keep cold and warmed index/prefix-cache tests separate. Add realistic coding-agent loops and novel text as a negative control; measure both cross-request repetitiveness and within-request reuse. Disable unrelated tuning changes across runs.

### 4.4 Collect system and application telemetry

```bash
# Separate terminal while a test runs; stop after run.
nvidia-smi --query-gpu=timestamp,index,name,memory.used,utilization.gpu,utilization.memory,power.draw,temperature.gpu \
  --format=csv -lms 500 > gpu.csv

# Optional host process view (Linux, sysstat package):
pidstat -r -u -p SERVER_PID 1 > cpu-ram.log
```

NVIDIA utilization counters are not precise DRAM bandwidth or tensor-core utilization; use Nsight Systems/Compute or supported profilers on representative runs to attribute transfers, kernels and stalls. Collect process RSS, total peak VRAM including scratch/KV/weights, transfer bytes, index construction and residency cost. The first test should not require a custom memory hierarchy, multi-GPU routing or new GPU GEMM kernel.

Record model/checkpoint and tokenizer hashes, runtime + ChromoFold commit, compiler/toolkit/driver, GPU UUID/topology, CPU, context, batch, sampling, KV format, cache/prefix settings, corpus hash, request ordering, warmups and failures. Save raw results, log files and GPU telemetry. Use identical warmup and duration rules; run at least 20 warm repetitions per selected configuration (per P7), interleave runs where practical, report median and p5/p95; record p99 if sample size permits. At scale use sustained throughput under a fixed latency objective.

### 4.5 Decision criteria (proposed experiment gates, not project claims)

| Metric | How to evaluate |
|---|---|
| Correctness | Exact match of greedy committed outputs, plus search/draft oracle parity; if sampling is tested, preserve the target distribution under native verification rather than demand text identity |
| Output generation speed | Committed output tokens / measured decode seconds per request; distinguish aggregate committed tok/s from per-request rate |
| Latency | TTFT, time per output token, p95/p99 end-to-end latency, proposal and verification costs |
| Acceptance | Accepted draft tokens / proposed draft tokens, coverage and committed tokens per target step |
| Memory | Peak VRAM, CPU RSS, index + source corpus + scratch, maximum useful corpus or batch at equal budget |
| Capacity | Largest workload fitting the same VRAM, latency target and correctness constraints |
| Reliability | Error/timeout/abstention separately counted; no silent backend fallback or data-boundary leaks |

For an initial go/no-go gate, propose: **zero correctness violations** and either at least **10% median committed decode throughput gain over the strongest comparable native control** with no more than 5% p95 latency regression, or a **meaningful capacity gain** (e.g. 2× usable historical corpus at equal memory/latency budget) with no regression in required correctness. Set these thresholds before benchmark execution and publish negative/inconclusive outcomes; tune based on agreed deployment SLO rather than cherry-picking. Measure the cost of indexing (including incremental refresh), not just query speed. Lower throughput may be acceptable if a previously infeasible workload fits within the agreed latency and resource limits.

## 5. Expected project outcome

The existing engine is not a drop-in inference speed booster. The path is to establish a native baseline first, close the real-corpus and prediction-validity gaps, implement the smallest opt-in proposer, then compare at real workload scale.

If the search backend does not beat the current native control in latency or throughput, retain it for capacity-oriented retrieval or sovereign-os cross-corpus memory workloads where compact exact search has independent value. If no practical use case beats that baseline, stop rather than add deployment complexity. Only then investigate hierarchical MoE storage. Bonsai and NVFP4 should continue to use their optimized numerical paths.

The ultimate goal is to make better use of CPU, GPU, RAM and VRAM by performing less redundant work and moving less unnecessary information — not to claim another universal quantization ratio.

**Evidence boundaries:** the proposed architecture, thresholds, speculative speed example and hardware placement are illustrative designs. Only explicitly attributed measurements are existing evidence. This document was validated against the current source/CLI documentation; hardware execution or a production inference backend was not implemented or rerun as part of authoring it.
