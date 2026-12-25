# ChromoFold benchmark / acceptance record

Copy this template into your local evidence directory. Record **observed** values only; leave unexecuted cells as INCOMPLETE rather than invent numbers.

## Scope

- Date/time UTC:
- Operator:
- Stage / lab:
- Claim being evaluated:
- Reference or strongest comparable baseline:
- Prespecified acceptance criteria:
- Hardware availability / unsupported capabilities:

## Reproducibility envelope

| Field | Value |
|---|---|
| ChromoFold commit + working tree status | |
| Runtime name + revision/version | |
| Checkpoint path/ID, pinned revision, weight hash | |
| Tokenizer ID/revision/hash | |
| Driver, CUDA toolkit, compiler and build target/flags | |
| OS / WSL kernel, CPU / core count, RAM | |
| GPU(s), UUID and topology, VRAM / power mode | |
| Selected CUDA_VISIBLE_DEVICES / runtime logical device | |
| Workload dataset/corpus hash, token count, alphabet size, query distribution | |
| Prompt and output budgets, context, batch/concurrency, request rate | |
| Quantization, KV format, prefix cache, parallelism, speculative mode/draft budget | |
| Seed, sampling, stopping rules | |
| Warmup, cold/warm cache state, repetitions, CI method | |
| Permission/data-boundary policy and historical vs evaluation split | |

## Correctness gates

| Gate | PASS / FAIL / INCOMPLETE | Evidence file / note |
|---|---|---|
| CPU access reconstruction | | |
| CPU count and locate vs brute force | | |
| GPU access and rank vs CPU golden | | |
| GPU count and locate vs CPU golden | | |
| ABI conformance/seams | | |
| GPU functional host/device-native tests | | |
| Independent C client vs raw oracle | | |
| Synthetic draft experiment limitations understood | | |
| Real held-out per-query proposer parity (future) | | |
| Greedy committed token parity (candidate vs native control; future) | | |
| Required sampling/quality checks (if applicable) | | |
| No silent fallback / cross-boundary leakage | | |

## Measurements

Use distinct rows per workload, model and runtime. Store raw trials and compute statistics separately. A/B are stock runtime controls. C/D are future integrations, absent until implemented.

| Mode | Corpus / context / concurrency | Committed output tok/s median (p5/p95, SD, CI) | Per-request decode tok/s | TTFT p50/p95 | TPOT p50/p95 | End-to-end p95 | Peak VRAM | Peak host RSS | Accepted/proposed, coverage | Failures / total |
|---|---|---|---|---|---|---|---|---|---|---|
| A: no speculation | | | | | | | | | | |
| B: strongest native control | | | | | | | | | | |
| C: ChromoFold CPU | INCOMPLETE until integration exists | | | | | | | | | |
| D: ChromoFold GPU | INCOMPLETE until integration exists | | | | | | | | | |

Search timing (each stage measured separately): kernel-only ___; GPU API ___; upload + kernel ___; round trip ___; end-to-end ___.

Index construction time ___; resident index bytes ___; source corpus bytes ___; transient workspace / build peak ___; on-disk fixture bytes ___; bound/metadata overhead ___.

## Outcome

- Valid correctness and matched controls?
- Candidate improvement vs A (percent):
- Candidate improvement vs strongest native control (percent):
- Capacity at equal memory **and** latency target:
- Throughput/latency trade-off:
- Known limitations / negative results / missing evidence:
- Status: PASS / FAIL / INCOMPLETE
- P10 workload proof: demonstrated / not demonstrated (specify correct batch/context and latency)
- Raw evidence paths and replay commands:

Never claim a ChromoFold inference gain from an engine-only benchmark or the native A/B comparison.
