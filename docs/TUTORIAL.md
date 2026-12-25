# ChromoFold — hands-on tutorial

**From a fresh checkout to a verified compressed-search engine, a native C caller, and reproducible LLM inference baselines.**

This is a practical lab, not another architecture proposal. Follow the exercises in order. Every lab tells you what to run, what to inspect, and what the result does (and does not) prove.

> **Current boundary:** The CPU index builder, CUDA search kernels, shared library, and synthetic draft demonstration exist today. The real-corpus builder input, production speculative proposer, and upstream llama.cpp/vLLM proposer integration are not yet available. The inference labs measure *existing runtime controls*, not a ChromoFold speedup. Do not run a hypothetical ChromoFold runtime option.

Read the [visual guide](VISUAL_GUIDE.md) for the underlying ideas, [results](RESULTS.md) for previous measured results, and the [inference integration and validation guide](INFERENCE_VALIDATION_GUIDE.md) for the future implementation plan. This tutorial follows the project's [constitution](../specs/00-constitution.md) and [measurement protocol](../specs/04-benchmarks.md).

![Tutorial roadmap: environment, CPU and GPU correctness, runtime controls, evidence, and future integration.](_assets/tutorial/lab-roadmap.svg)

## Choose your route

| Route | Labs | Prerequisites | What you achieve |
|---|---|---|---|
| CPU-only | 1–3 | Linux shell, C++ compiler, Make, Python | Generate a synthetic index and prove CPU oracle correctness |
| Engine developer | 1–7 | NVIDIA CUDA toolkit + usable GPU | Verify GPU access/rank/search and shared-library calls |
| LLM operator | 1–3, 8–12, then 4–7 when CUDA development is available | Supported inference runtime, local checkpoint, sufficient VRAM | Record native controls and telemetry |
| Integration developer | All labs, then 13 | Engine + runtime toolchains | A validated starting point for the new proposer |

The examples use one NVIDIA GPU at a time. Test a second card only after the first configuration is recorded. A user may already have an installed runtime; it is not necessary to rebuild or replace it unless its version lacks the required support.

---

## Lab 1 — Prepare the environment

**Goal:** Confirm your build tools, GPU driver and CUDA compiler are three independent prerequisites.

### 1.1 Linux or WSL2

![Native Linux uses its Linux NVIDIA driver, while WSL2 uses the Windows driver and a Linux CUDA toolkit.](_assets/tutorial/linux-wsl.svg)

On native Debian/Ubuntu Linux, install the basic development tools if missing:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential python3 python3-venv \
  cmake curl ca-certificates
```

Install a supported NVIDIA driver and CUDA toolkit according to the [NVIDIA CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/). Choose a toolkit supporting your GPU architecture and host compiler; do not replace a working installation arbitrarily.

On Windows, make sure WSL2 is installed and updated. In PowerShell:

```powershell
wsl --list --verbose
wsl --update
```

Open an existing WSL2 Linux distribution. Install the same base Linux build tools there. Follow [NVIDIA's CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/) for the CUDA **toolkit**. Do **not** install a Linux NVIDIA display/kernel driver inside WSL; WSL receives the driver from Windows. Keep source and build outputs in your Linux home filesystem (rather than a mounted Windows path) where practical.

### 1.2 Validate tools individually

```bash
git --version
make --version | head -n 1
g++ --version | head -n 1
python3 --version

# GPU track only:
nvidia-smi -L
nvidia-smi
nvcc --version
nvcc --list-gpu-code
```

Expected:

- Git, Make, G++ and Python print versions.
- NVIDIA-SMI lists the actual available GPU(s) on the GPU track.
- NVCC prints the **installed toolkit/compiler** version; the CUDA version displayed by NVIDIA-SMI is a driver compatibility indication, not proof that NVCC is installed.
- NVCC lists the intended GPU code target.

CPU-only readers can proceed even without NVIDIA-SMI and NVCC. A missing GPU is **INCOMPLETE for GPU qualification**, not a failure of the CPU lab.

**Checkpoint:** CPU build tools available; GPU driver and matching toolkit separately verified if following the GPU track.

### 1.3 Select a GPU and build target

![Example CUDA target selection for Turing, Ampere, Ada and Blackwell GPUs.](_assets/tutorial/gpu-architecture.svg)

| Example card | Compute capability | ARCH |
|---|---:|---|
| RTX 2080 Ti | 7.5 | sm_75 (repository default) |
| RTX 3060 Ti | 8.6 | sm_86 |
| RTX 4090 | 8.9 | sm_89 |
| RTX 5090 / RTX PRO 6000 Blackwell | 12.0 | sm_120 |

Use the [NVIDIA compute-capability table](https://developer.nvidia.com/cuda-gpus) to confirm other devices. Newer targets require a toolkit which knows those architectures.

For the examples below, choose a single Blackwell GPU (replace the example index and target for your actual card):

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version \
  --format=csv
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export ARCH=sm_120
nvcc --list-gpu-code | grep -w "$ARCH"
```

Using a GPU UUID from NVIDIA-SMI instead of an ordinal is recommended on a heterogeneous machine. CUDA renumbers visible devices; a process selecting physical GPU 2 alone generally sees logical device 0. NVIDIA-SMI can still list additional physical devices; verify the benchmark's own device line. A 96 GB card and a 32 GB card are separate memory domains, not a single 128 GB allocation.

**Checkpoint:** The compiler supports the chosen target and you know the selected GPU identity. If changing ARCH later, rebuild and recheck hardware identity before comparing results.

---

## Lab 2 — Checkout and capture the reproducibility envelope

**Goal:** Keep all outputs in a named evidence directory outside the repository and record the exact hardware/source configuration.

```bash
git clone https://github.com/cyberpunk042/chromoFold.git
cd chromoFold
export CF_ROOT="$PWD"
export LAB="$HOME/chromofold-lab/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$LAB"
printf 'CF_ROOT=%s\nLAB=%s\n' "$CF_ROOT" "$LAB"
set -o pipefail

git rev-parse HEAD | tee "$LAB/chromofold-commit.txt"
git status --short | tee "$LAB/chromofold-status.txt"
uname -a > "$LAB/os.txt"
lscpu > "$LAB/cpu.txt"
free -h > "$LAB/ram.txt"
g++ --version > "$LAB/compiler.txt"
python3 --version > "$LAB/python.txt" 2>&1
```

On a GPU machine also run:

```bash
nvidia-smi -q > "$LAB/gpu-details.txt"
nvidia-smi topo -m > "$LAB/gpu-topology.txt" 2>&1
nvcc --version > "$LAB/cuda.txt"
printf 'ARCH=%s\nCUDA_VISIBLE_DEVICES=%s\n' \
  "$ARCH" "$CUDA_VISIBLE_DEVICES" > "$LAB/gpu-selection.txt"
```

A topology query may be limited on WSL; record that limitation instead of inventing link information. Save the shell commands and model/runtime versions later as well. In new terminals export the **same actual values** of CF_ROOT and LAB printed above, select the same GPU, and enable pipefail where piping to tee.

The examples below assume a fresh clone and Bash. Run command blocks one at a time and stop on unexpected nonzero exits. Do not commit this local evidence directory: it can contain model identifiers, prompts, measurements and system details. Only publish reviewed, non-sensitive artifacts.

**Checkpoint:** The checkout commit, tools and chosen hardware are identifiable. If you need to reproduce a prior run, check out that recorded commit before starting.

---

## Lab 3 — Build your first index (no GPU needed)

**Goal:** Generate a deterministic synthetic token corpus; build a wavelet and an FM-index; verify CPU correctness against independent brute-force search.

![Build is offline on CPU; CUDA consumes the serialized index and validates against reference answers.](_assets/tutorial/build-query.svg)

The native builder is self-contained. It does not require the sibling Python/Warp prototype, CUDA, a model download, or a serving runtime.

### 3.1 Construct a small index

```bash
cd "$CF_ROOT"
make build/build_index

"$CF_ROOT/build/build_index" "$LAB/demo.cfrw" \
  --n 50000 --vocab 64 --seed 7 \
  --queries 4096 --rank 4096 --patterns 128 --plen 4 \
  --sa-sample 16 --fm "$LAB/demo.cffm" \
  --dump-tokens "$LAB/demo.toks" \
  | tee "$LAB/build-index.log"
```

The command selects a 50,000-token **generated** stream, with a 64-symbol vocabulary. The builder transforms the stream with the Burrows–Wheeler transform, stores its navigable wavelet representation using RRR-coded bitvectors, and builds the FM-index with sampled suffix-array positions. A unique end sentinel is added: the BWT length becomes 50,001.

| Output | Meaning |
|---|---|
| demo.toks | Generated raw int32 token IDs, with an int64 element count header |
| demo.cfrw | RRR-wavelet test fixture including access and rank reference vectors |
| demo.cffm | FM-index test fixture including count and locate reference vectors |
| build-index.log | Size accounting, build information and CPU self-checks |

Expected correctness markers (these are actual lines observed in a CPU-only execution of this recipe when authoring the tutorial):

```text
self-check: CPU access == BWT  OK
self-check: CPU count == naive AND CPU locate == naive  OK
```

The example should also report 50,001 BWT symbols, vocabulary 64 and 144 patterns (128 requested plus 16 generated test patterns). Timing and corpus details may vary across toolchains. Both self-checks must say OK and the builder must exit successfully.

The command does **not** ingest an external .toks file. The current builder creates its own deterministic corpus. To index a real tokenized document or model history, the extension described in Lab 13 is needed.

### 3.2 Understand count and locate before measuring them

![For A B C A B D A B C, searching A B C returns a count of two and offsets zero and six.](_assets/tutorial/count-locate.svg)

- **Access** retrieves a symbol in the represented sequence (here BWT order).
- **Rank** counts occurrences before a position in that representation.
- **Count** returns the number of exact occurrences of a pattern in the indexed original text.
- **Locate** returns the original corpus positions. It walks to sampled suffix-array landmarks and can cost more than count.

The current builder maps a raw token ID t to indexed symbol t + 1 and reserves 0 for the sentinel. This mapping matters when querying via the ABI. It does not mean token ID zero is invalid in the original corpus.

### 3.3 Check an independent raw-token query

On a little-endian x86-64 host, read the generated .toks file and count occurrences of the raw token pattern [0, 1]. This Python script is an independent sanity oracle, **not a throughput baseline**:

```bash
python3 - "$LAB/demo.toks" <<'PY' | tee "$LAB/raw-count.log"
from pathlib import Path
import struct
import sys

data = Path(sys.argv[1]).read_bytes()
n, = struct.unpack_from("<q", data)
assert n == 50_000
assert len(data) == 8 + 4 * n
tokens = struct.unpack_from(f"<{n}i", data, 8)
print(sum(a == 0 and b == 1 for a, b in zip(tokens, tokens[1:])))
PY
```

The authoring CPU run produced 165 occurrences for this exact configuration. Your independent count is the oracle for **your** fixture. Keep this file; Lab 6 will compare its value with the GPU ABI response.

### 3.4 Interpret memory correctly

```bash
stat -c '%s %n' "$LAB/demo.toks" "$LAB/demo.cfrw" "$LAB/demo.cffm"
grep 'memory:' "$LAB/build-index.log"
```

![Example measured fixture sizes: raw 32-bit tokens, hypothetical six-bit packed payload, reported index bytes and serialized CFFM fixture.](_assets/tutorial/index-accounting.svg)

Observed in the CPU-only documentation run (x86-64, G++ 14.2.0, source at the main commit immediately preceding this tutorial):

| Quantity | Bytes | Explanation |
|---|---:|---|
| Raw int32 token payload | 200,000 | 50,000 × four bytes |
| Raw packed tokens (theoretical six-bit payload, no metadata) | 37,500 | Not an indexed search structure |
| Searchable index (builder-reported estimate) | 43,092 | RRR data, FM count table and sampled suffix array |
| Golden test vectors (reported) | 36,380 | Test patterns and expected answers |
| Full CFFM file size on disk | 79,484 | Serialized index + reference test data |

The builder currently reports a 72-byte header constant whereas the v1 layout here serializes 84 header bytes (12-byte discrepancy). The sum of the reported index and golden bytes is therefore 12 bytes below the measured file size. Use actual file size for storage accounting; use measured device allocations for GPU memory. This tutorial documents rather than silently changes the engine accounting.

The reported index is about 4.64× smaller than **raw int32** in this fixture; it is larger than the theoretical six-bit packed-raw payload. It supplies indexed search that the latter does not supply. Do not infer compression for real LLM vocabularies from this 64-symbol synthetic example.

**Checkpoint:** Both CPU self-checks pass, raw query oracle saved, accounting understood. You have built the search data structure, not run model inference.

---

## Lab 4 — Verify GPU queries over the same fixture

**Goal:** Use a CUDA implementation to read, rank, count and locate on the CPU-generated index. No generated reference files from Warp are needed for these commands.

Before building for a different GPU target, run the following only in the checked-out repository root. **Warning:** make clean deletes build/ and benchmarks/refs/ (including generated reference fixtures) and the packaging build. Keep any important generated artifacts outside those directories first. LAB from Lab 2 is outside the repository.

```bash
cd "$CF_ROOT"
# On the GPU track, ARCH must be set to the selected card.
: "${ARCH:?Set ARCH in Lab 1}"
make clean
make ARCH="$ARCH" build/rrr_wavelet build/fm_search

"$CF_ROOT/build/rrr_wavelet" "$LAB/demo.cfrw" \
  | tee "$LAB/gpu-wavelet.log"

"$CF_ROOT/build/fm_search" "$LAB/demo.cffm" \
  | tee "$LAB/gpu-fm.log"
```

If make clean removed your CPU builder executable, the fixtures in LAB survive; rerun make build/build_index when needed. The runtime output should identify your actual device and compute capability.

Expected output **patterns**, not fixed rates:

```text
M4 (wavelet wiring) ...
device ... (sm_...), CUDA ...
... BIT-IDENTICAL ...
M7 — FM-index count + locate ...
... BIT-IDENTICAL ...
```

Inspect the table rows, not only the final prose or command exit code. Some benchmark tools print a skip/mismatch and continue. Require a real result row, successful access AND rank, and successful count AND locate against the reference (the success pair is printed as BIT-IDENTICAL ✓ | ✓ for each test row). Treat "skip", "FAIL", or any mismatch as not passing; a GPU-less execution is INCOMPLETE.

### 4.1 Read the metrics

| Label | Unit/meaning |
|---|---|
| RRR b/t, pack b/t | Bits of representation per token |
| access ns, rank ns | Amortized kernel time per queried operation, not interactive wall-clock latency |
| index MB | Check which index component is included; the kernel's field may describe the RRR arrays rather than the complete FM-index |
| count Mpat/s | Millions of patterns counted per second for the measured GPU batch |
| locate time | Time to recover matching occurrence positions; not equivalent to count |
| BIT-IDENTICAL / MATCH | The result agrees with its reference for the tested data |

The documented reference GPU (RTX 2080 Ti) is not the performance expectation for your own GPU, vocabulary, data distribution or batch. Test correctness first; characterize performance in Lab 11.

For a larger built-in native run (optional, substantially more data and time):

```bash
make ARCH="$ARCH" build-index | tee "$LAB/build-index-full.log"
```

It builds the default two-million-token fixture and compares GPU access/rank and FM search. The CPU-only minimal command in Lab 3 is preferred for initial troubleshooting.

**Checkpoint:** GPU device and correctness rows confirmed on the same small fixture. If not, resolve before benchmarking a model.

---

## Lab 5 — Build the native shared library and verify its ABI

**Goal:** Show that an external application can link the public interface rather than directly depend on internal CUDA headers.

```bash
cd "$CF_ROOT"
# Change CUDA_LIB if the toolkit libraries are installed elsewhere.
export CUDA_LIB=/usr/local/cuda/lib64
test -d "$CUDA_LIB" && ls "$CUDA_LIB"/libcudart.so*

make -C packaging ARCH="$ARCH" CUDA_LIB="$CUDA_LIB" lib
make -C packaging ARCH="$ARCH" CUDA_LIB="$CUDA_LIB" seams \
  | tee "$LAB/abi-seams.log"
ls -lh packaging/build/libchromofold.so
ldd packaging/build/libchromofold.so | tee "$LAB/ldd.log"
```

Expected:

- The file packaging/build/libchromofold.so exists.
- ABI conformance tests and supported fixture-header seams pass ("seams: PASS").
- ldd resolves CUDA/runtime dependencies with no "not found" entries.

For a no-CUDA header check only, make -C packaging seam-check builds a pure-C executable; run packaging/build/seam_check packaging/fixtures/tiny.cfrw from the root to check that fixture. The full "seams" target still builds and links a CUDA shared library, even though conformance itself does not require a GPU.

### 5.1 Run real hardware tests through libchromofold.so

```bash
make -C packaging ARCH="$ARCH" CUDA_LIB="$CUDA_LIB" functional \
  | tee "$LAB/abi-functional.log"
make -C packaging ARCH="$ARCH" CUDA_LIB="$CUDA_LIB" functional-host \
  | tee "$LAB/abi-host.log"
make -C packaging ARCH="$ARCH" CUDA_LIB="$CUDA_LIB" functional-device \
  | tee "$LAB/abi-device.log"
```

The functional test checks count and locate; the host and device convenience tests check count through their respective paths and exercise their null-argument contracts. Look for explicit PASS and bit-identical/match output. These tests use the repository's tiny committed fixtures, not your model's weights. Separate tests isolate ABI functionality from any future runtime integration.

![Host-pointer ABI transfers queries/results each call; the device-native ABI works on resident buffers supplied by the caller.](_assets/tutorial/abi-paths.svg)

| Interface | When to use |
|---|---|
| cf_fm_host_load / count / ranges / locate / free | Simple native integration from C, Rust or Python using host arrays; underlying search runs on GPU |
| cf_fm_host_view + cf_fm_*_async | Device-native consumer with existing device buffers and stream; loaded index must outlive all queries |
| CPU FmIndex in sovereign-os | Independent CPU-native search; not the same as the host convenience GPU wrapper |

The [public C header](../include/chromofold/chromofold_search.h) is the contract. Do not include the internal CUDA detail header in an external translation unit defining the public ABI structs. In a real hot path keep allocation, upload and readback out of the query loop unless measured and justified.

**Checkpoint:** Shared library built, ABI seams passed, GPU hardware tests explicitly passed. If only ABI seams pass, hardware behavior remains unverified.

---

## Lab 6 — First independent C client: query your generated corpus

**Goal:** Use only the public C header and shared library to count [0, 1] in your own synthetic index, then compare with the raw CPU oracle from Lab 3.

Create a small C file in your external LAB directory (not the repository). The sample accepts only a locally generated, trusted CFFM fixture. It bounds the file size and handles basic I/O and API failures; it is not a general untrusted-input parser or a production service.

```bash
cat > "$LAB/query.c" <<'C'
#include "chromofold/chromofold_search.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s trusted.cffm\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 2; }
    long size = ftell(f);
    if (size <= 0 || size > 64L * 1024 * 1024 ||
        fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return 2;
    }
    uint8_t *bytes = malloc((size_t)size);
    if (!bytes) { fclose(f); return 2; }
    size_t read = fread(bytes, 1, (size_t)size, f);
    fclose(f);
    if (read != (size_t)size) { free(bytes); return 2; }

    cf_fm_host_index *ix = NULL;
    cf_status st = cf_fm_host_load(bytes, (size_t)size, &ix);
    free(bytes);
    if (st != CF_OK || !ix) {
        fprintf(stderr, "load failed: %d\n", (int)st);
        return 3;
    }
    /* Raw tokens [0, 1] map to indexed symbols [1, 2]. */
    const int32_t pat[] = {1, 2};
    const int32_t start[] = {0};
    const int32_t len[] = {2};
    uint32_t count = 0;
    st = cf_fm_host_count(ix, pat, start, len, 1, &count);
    cf_fm_host_free(ix);
    if (st != CF_OK) {
        fprintf(stderr, "count failed: %d\n", (int)st);
        return 4;
    }
    printf("%" PRIu32 "\n", count);
    return 0;
}
C

cc -std=c11 -Wall -Wextra \
  -I"$CF_ROOT/include" "$LAB/query.c" \
  -L"$CF_ROOT/packaging/build" -lchromofold \
  -L"$CUDA_LIB" -lcudart \
  -Wl,-rpath,"$CF_ROOT/packaging/build" \
  -Wl,-rpath,"$CUDA_LIB" \
  -o "$LAB/query"
ldd "$LAB/query"
```

The current public header may emit a harmless nested-comment warning under -Wall (from a wildcard in a comment); do not suppress unrelated diagnostics. That existing warning is not an example compile error. The sample is syntax-checked without requiring a GPU, but linking/execution below requires the built CUDA library.

Run it on your LAB fixture:

```bash
"$LAB/query" "$LAB/demo.cffm" | tee "$LAB/gpu-count.log"
cmp "$LAB/raw-count.log" "$LAB/gpu-count.log" &&
  echo "PASS: independent raw count equals C ABI GPU count"
```

Expected: a numeric count from each oracle and cmp success. The earlier CPU documentation run returned 165; the two results must agree for the actual fixture on your machine. A mismatched count, load failure or missing GPU is not a passing result.

You have now demonstrated Program → C ABI → GPU-resident index → exact count using your own caller. To derive original positions, the public ABI also exposes cf_fm_host_ranges and cf_fm_host_locate; use the returned suffix interval to locate rows and compare positions with a brute-force scan. This sample intentionally keeps the first external exercise minimal (count only), while Lab 5 covers count and locate through the existing package test.

**Checkpoint:** Independent count matches, external linking works. This is genuine compressed search, but still over synthetic tokens.

---

## Lab 7 — Run the current speculative draft demonstration

**Goal:** Observe the existing one-token prediction experiment without confusing it with runtime acceleration.

```bash
cd "$CF_ROOT"
make ARCH="$ARCH" build/build_index build/spec_draft_demo

"$CF_ROOT/build/build_index" "$LAB/draft.cfrw" \
  --n 200000 --vocab 64 --seed 7 --sa-sample 8 \
  --fm "$LAB/draft.cffm" --dump-tokens "$LAB/draft.toks" \
  | tee "$LAB/draft-build.log"

# Use the executable directly: preserve each individual exit status.
(
  set -euo pipefail
  for L in 2 4 8; do
    "$CF_ROOT/build/spec_draft_demo" "$LAB/draft.toks" \
      "$LAB/draft.cffm" "$L" | tee "$LAB/draft-L${L}.log"
  done
)
```

The equivalent convenience target is make ARCH="$ARCH" spec-draft. Its shell loop can mask an earlier failed exit status with a following echo; the above explicit calls in a fail-fast subshell and log inspection ensure every requested length actually ran successfully. Do not interpret a partial sweep as PASS.

Look for:

- FM occurrence-set correctness gate against brute force (the demo only checks a subset of queries).
- FM and hash hit rates and coverage denominators.
- Index bytes versus hash estimates across n-gram lengths.
- No correctness-gate failure messages.

![Current synthetic demonstration compared with the requirements for real-corpus evaluation.](_assets/tutorial/draft-boundary.svg)

The reported aggregate hit-rate and memory comparison is an existing research demonstration, not an as-of-time held-out evaluation. As explained in the [validation guide](INFERENCE_VALIDATION_GUIDE.md), the code excludes the self occurrence but not all future matches, uses a packed uint64 hash key that can collide at larger vocabularies, does not enforce per-query prediction parity, and retains the source corpus on the host. Tie-breaking may differ. Count all source tokens, scratch and index memory, and fix the temporal split and key/parity handling before testing real model predictions.

### Optional further engine exercises

The main native search lab avoids the prototype. Other benchmark targets may need the research prototype's Python environment; use only a locally available authorized checkout and compatible frozen reference versions. Read [CLAUDE.md](../CLAUDE.md) and [results](RESULTS.md) before running:

| Existing target | What it explores | Caveat |
|---|---|---|
| suffix-array | GPU vs CPU index construction | Native; large offline build not inference |
| fused-matmul | Fused decode vs dense reference | Reference generation may need prototype; M22 negative comparison vs optimized INT4 |
| kv-attention | Compressed attention vs dense | Reference generation may need prototype; not vs native quantized cache |
| sparse-gather | Selective decode vs decompress-all | Reference generation may need prototype |
| rans | Block entropy coding crossover | Reference generation may need prototype |
| delta | Cross-sequence reference/delta encoding | Python/numpy exporter; near-identical synthetic sequences |

Example (only with an existing prototype venv, not required by the core tutorial):

```bash
make ARCH="$ARCH" PYTHON="$HOME/warp-solar-system-shaders/.venv/bin/python" \
  fused-matmul | tee "$LAB/fused-matmul.log"
```

Do not create fake goldens or substitute arbitrary Python fixtures if the prototype is unavailable. Compare the right baseline; see [M22](m22-real-expert-bank-measurement.md) for actual negative results, and [KV backend findings](../integrations/llama.cpp/runtime/KV_BACKEND_FINDINGS.md) for native quantized KV overlap.

**Checkpoint:** Synthetic experiment reproduced as an exploratory result only. No model has been accelerated yet.

---

## Lab 8 — Prepare real inference controls

**Goal:** Establish the target-model baseline and native speculative decoding baseline before a ChromoFold proposer exists.

![Compare ordinary inference, native speculative mode and a future ChromoFold backend on identical inputs and target configuration.](_assets/tutorial/runtime-baseline.svg)

Test the same checkpoint, tokenizer, runtime version, GPU, context, KV format, sampling seed, concurrency and request list within each comparison. Different models are separate experiments. Do not attribute a model-format change (e.g. FP16 → NVFP4) to ChromoFold.

Two suggested targets:

- **Bonsai 2.5 GGUF** in a compatible llama.cpp build. Bonsai packs ternary weights; verify your precise model variant and build support. Use its native numerical kernels.
- **NVIDIA Qwen4-35B-A3B-NVFP4** in a compatible vLLM build with ModelOpt mixed-precision and Qwen4 support. Use native Blackwell FP4 acceleration where supported. The [model card](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) reports a 46.88 GB mixed-precision checkpoint; extra VRAM is required for runtime allocations. A single 96 GB card is a candidate to test, not a guarantee; its published evaluation used a different multi-GPU configuration.

The first time, choose the smallest supported checkpoint you can run stably on one device. Use a 32 GB 5090 for a small supported model, or your 96 GB PRO 6000 for a larger one. The 4090 does not have native Blackwell FP4 execution; avoid attributing a backend change to ChromoFold.

Set target-server host to 127.0.0.1 for these local experiments. Do not expose an unauthenticated server to the LAN/internet. Download model weights from trusted sources; record revision and hash, review model code before enabling any remote-code execution. Check available disk/VRAM before loading. Never benchmark a private corpus against an untrusted shared service.

### Baseline matrix

| ID | Configuration | Availability |
|---|---|---|
| A | Stock runtime, no speculation | Today |
| B | Stock runtime, native n-gram/suffix (or strongest supported MTP/draft mode) | Today if supported by checkpoint and runtime |
| C | ChromoFold CPU-native proposer + same target | Future |
| D | ChromoFold GPU proposer + same target | Future |

If native mode B is unsupported by the target architecture or version, identify the strongest supported alternative. Do not record an unsupported mode as measured. No C or D values should be filled in today.

---

## Lab 9 — llama.cpp + GGUF (Bonsai path)

**Goal:** Run A and B on a local llama.cpp build, collect the same coding-task data for each.

### 9.1 Pin the runtime and checkpoint

If you already have a suitable source checkout and binary, use it. For a fresh build, retrieve a known compatible upstream commit (replace the placeholder with the actual reviewed commit or tag; no universal pinned revision is asserted by this tutorial):

```bash
git clone https://github.com/ggml-org/llama.cpp.git "$HOME/llama.cpp"
cd "$HOME/llama.cpp"
read -r -p 'Reviewed llama.cpp commit or tag: ' LLAMA_COMMIT
test -n "$LLAMA_COMMIT" && git checkout --detach "$LLAMA_COMMIT" &&
  cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release &&
  cmake --build build --config Release -j2 --target llama-server
```

Enter a reviewed revision when prompted and confirm checkout succeeded before building. Follow the [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) if your backend/build differs. Capture the actual revision and server help output:

```bash
export LLAMA_ROOT="$HOME/llama.cpp"
export LLAMA_SERVER="$LLAMA_ROOT/build/bin/llama-server"
export GGUF="/absolute/path/to/your/bonsai-2.5.gguf"
test -x "$LLAMA_SERVER" && test -f "$GGUF"

git -C "$LLAMA_ROOT" rev-parse HEAD > "$LAB/llama-commit.txt"
"$LLAMA_SERVER" --help > "$LAB/llama-help.txt" 2>&1
sha256sum "$GGUF" > "$LAB/bonsai.sha256"
grep -E -- '--spec-type|ngram-mod|--parallel|--host' "$LAB/llama-help.txt"
```

Bonsai is not a required model: substitute any compatible GGUF, but record its identity and keep it fixed. If the build lacks the documented [speculative modes](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) or SPEED-Bench client, select a compatible reviewed revision before comparing.

### 9.2 Start baseline A (server terminal)

```bash
# Use the same CUDA_VISIBLE_DEVICES selection from Lab 1.
"$LLAMA_SERVER" -m "$GGUF" -c 8192 -ngl 99 --np 1 \
  --host 127.0.0.1 --port 9931 --jinja --spec-type none \
  2>&1 | tee "$LAB/llama-A-server.log"
```

A context of 8192 is initial and may need to be lowered if not supported. Confirm all requested settings were applied and that the expected layers/model loaded; if offloading or changing context is necessary, apply the same settings to both A and B and record them.

### 9.3 Smoke a request (client terminal)

Use the same LAB, LLAMA_ROOT and server port; verify readiness:

```bash
curl --fail-with-body -s http://127.0.0.1:9931/health
curl --fail-with-body -s http://127.0.0.1:9931/v1/models
```

Then use the native completion endpoint for a small deterministic smoke:

```bash
curl --fail-with-body -s http://127.0.0.1:9931/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Write a short Python function that adds two integers.","n_predict":64,"temperature":0,"seed":42,"stream":false}' \
  | tee "$LAB/llama-A-smoke.json"
```

Expected: successful completion response. The output text is not fixed in this tutorial. Model templates, parameters and versions affect generated tokens. A health result alone does not prove inference works.

### 9.4 Run SPEED-Bench for A

In the reviewed source checkout, [SPEED-Bench's client](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/speed-bench/README.md) requires its Python dependencies and may fetch its public benchmark dataset. If the dataset is unavailable, record INCOMPLETE and use an explicitly controlled local dataset instead, with the same prompts for all modes.

```bash
cd "$LLAMA_ROOT"
python3 -m venv "$LAB/llama-bench-venv"
source "$LAB/llama-bench-venv/bin/activate"
python -m pip install -r tools/server/bench/speed-bench/requirements.txt
python -m pip freeze > "$LAB/llama-bench-pip.txt"

python tools/server/bench/speed-bench/speed_bench.py \
  --url localhost:9931 --bench qualitative --category coding \
  --osl 256 --concurrency 1 --output "$LAB/llama-A.json"
```

Use a workload fitting the model's context budget (prompt plus generated tokens); check error counts. If A fails, do not continue until it passes or consistently adjust the configuration.

### 9.5 Restart in mode B

Stop the A server (Ctrl+C in its own terminal). Ensure its GPU memory is released. Start B with every non-speculation parameter unchanged:

```bash
"$LLAMA_SERVER" -m "$GGUF" -c 8192 -ngl 99 --np 1 \
  --host 127.0.0.1 --port 9931 --jinja --spec-type ngram-mod \
  2>&1 | tee "$LAB/llama-B-server.log"
```

Wait for readiness; repeat exactly the same completion smoke, save as llama-B-smoke.json; run client again:

```bash
cd "$LLAMA_ROOT"
source "$LAB/llama-bench-venv/bin/activate"

python tools/server/bench/speed-bench/speed_bench.py \
  --url localhost:9931 --bench qualitative --category coding \
  --osl 256 --concurrency 1 --output "$LAB/llama-B.json"

python tools/server/bench/speed-bench/speed_bench_compare.py \
  --baseline "$LAB/llama-A.json" --speculative "$LAB/llama-B.json" \
  | tee "$LAB/llama-A-vs-B.txt"
```

If the selected native mode never proposes tokens for the workload, treat that as an informative negative/abstention and measure an appropriate repetition-heavy category with the same controls. Native speculation can lose on some workloads; do not cherry-pick. Repeat the client across the same dataset/configurations per Lab 11 to establish distributions.

The client reports timing and acceptance statistics. Greedy token-sequence parity must also be checked using actual returned token IDs from a supported runtime interface or a controlled instrumented test. Do not use synthetic-acceptance flags; they do not produce valid correctness evidence. Text equality alone is not a complete token-level verifier.

**Checkpoint:** A and B tested, model identity and runtime pinned, raw logs and JSON available. These are **native llama.cpp** numbers, not ChromoFold performance.

---

## Lab 10 — vLLM + NVFP4 (Qwen path)

**Goal:** Establish the same native controls using a different model/runtime pair, keeping NVFP4 tensors in their native computation path.

Use a separately managed Python environment (or a pinned container) with a vLLM build supporting the exact model revision, GPU and CUDA driver. Read the [vLLM installation/quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/) and [NVIDIA checkpoint instructions](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4). A generic stable release may not support a new model; validate model-loading support before testing. Do not install packages directly into your system Python.

In the chosen environment, obtain the version and help:

```bash
vllm --version | tee "$LAB/vllm-version.txt"
vllm serve --help > "$LAB/vllm-serve-help.txt"
vllm bench serve --help > "$LAB/vllm-bench-help.txt"
python -m pip freeze > "$LAB/vllm-pip.txt"
```

Find the argument availability for the benchmark/revision in the pinned build.

### 10.1 Native baseline

Example checkpoint from the NVIDIA model card (substitute a pinned locally downloaded snapshot path or an explicitly supported revision of this repository). Set MODEL to the **exact same path or ID** for both server and client environments. Prefer pinned local snapshots when repeatability requires them.

```bash
export MODEL="nvidia/Qwen4-35B-A3B-NVFP4"
export CTX=8192
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --max-model-len "$CTX" \
  2>&1 | tee "$LAB/vllm-A-server.log"
```

This is a conservative starting trial, not a guarantee the published checkpoint fits one GPU or starts without additional model-specific supported flags. The model card's own evaluation used four GB300 GPUs and expert parallelism. If it is unsupported on your single card/build, record why and use a compatible deployment or checkpoint, then run all arms under the same configuration. Record the actual loaded precision, backend, model path/revision, context, GPU allocation, KV format and parallelism.

Client terminal:

```bash
curl --fail-with-body -s http://127.0.0.1:8000/health
curl --fail-with-body -s http://127.0.0.1:8000/v1/models

vllm bench serve --backend openai --endpoint /v1/completions \
  --port 8000 --model "$MODEL" --dataset-name random \
  --random-input-len 1024 --random-output-len 256 \
  --num-prompts 50 --max-concurrency 1 --request-rate inf \
  --seed 42 --temperature 0 --save-result --result-dir "$LAB" \
  --result-filename vllm-A-random.json
```

Use the same model name returned by the server if it was served under an alias, and an appropriate tokenizer path when needed. The [vLLM bench serve CLI](https://docs.vllm.ai/en/stable/cli/bench/serve/) is version-dependent; inspect help for result file, datasets and request limits. Random data is a smoke workload, intentionally not chosen to favor suffix speculation.

### 10.2 Native suffix baseline

Stop original server; restart with the same checkpoint, GPU and configuration, adding native speculative suffix mode if supported:

```bash
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --max-model-len "$CTX" \
  --speculative-config '{"method":"suffix","num_speculative_tokens":4}' \
  2>&1 | tee "$LAB/vllm-B-server.log"
```

The [suffix documentation](https://docs.vllm.ai/en/stable/features/speculative_decoding/suffix/) describes GPU-resident cross-request corpus and longest-match lookup, with version/model/backend compatibility limits. If suffix is unsupported, select the strongest compatible built-in n-gram or MTP control and document its settings instead. Do not silently fall back and label the result suffix performance.

Rerun the exact same client command, changing only result filename to vllm-B-random.json. Also save server metrics before/after each fixed-duration test:

```bash
curl --fail-with-body -s http://127.0.0.1:8000/metrics \
  > "$LAB/vllm-B-metrics-after.txt"
```

Repeat on held-out actual code/agent data using the version's documented benchmark dataset options. Match input/output length, request order and cache warm state. Report unsuccessful requests and achieved request rate; random prompts alone cannot establish a workload win for speculative prediction.

**Checkpoint:** Valid vLLM controls, or clearly recorded unsupported configurations. NVFP4 executes through the runtime's native kernel; no additional ChromoFold weight compression or inference speedup demonstrated.

---

## Lab 11 — Measure impact and collect evidence

**Goal:** Know precisely where time, memory, energy and correctness went before deciding whether an optimization helped.

![Request timeline distinguishes time to first token, per-output-token time and end-to-end latency.](_assets/tutorial/latency-timeline.svg)

| Metric | How to read it |
|---|---|
| TTFT | Request start to first output token, including queue/prefill |
| TPOT | Average time per subsequent output token (typically excludes TTFT, check runtime definition) |
| Per-request decode tok/s | Committed generated tokens per decode time; for a first-to-last interval use subsequent token count |
| Aggregate output tok/s | All committed emitted tokens divided by total wall-clock benchmark time |
| Acceptance rate | Accepted draft tokens / proposed draft tokens; not identical to coverage or committed tokens per verification step |
| Peak VRAM / host RSS | Total process/device allocations under stated workload, not just index bytes |
| Capacity | Largest useful corpus, active batch or context fitting the fixed budget and latency objectives |
| Power / energy | Integrate measured power samples over elapsed time; joules per committed output token includes all measured relevant devices |

### 11.1 Collect telemetry during each mode

In a separate monitoring terminal, keep the same LAB, GPU selection and run tag. Replace SERVER_PID with actual running process ID if using pidstat. Monitor workers separately if the runtime spawns multiple processes.

```bash
RUN=llama-A
nvidia-smi --query-gpu=timestamp,index,name,memory.used,utilization.gpu,utilization.memory,power.draw,temperature.gpu \
  --format=csv -lms 500 > "$LAB/$RUN-gpu.csv"
```

Stop the monitor after that run (Ctrl+C). Repeat with run-specific file names. On WSL some fields may be unavailable; note them. NVIDIA-SMI GPU utilization and memory utilization are not measured tensor-core occupancy or true DRAM bandwidth. Use supported Nsight profiling on representative executions to see actual transfer and kernel costs.

Optional host monitoring (Linux sysstat package, if installed):

```bash
pidstat -u -r -p SERVER_PID 1 > "$LAB/$RUN-host.log"
```

Measure total relevant CPU memory and GPU memory (including weights, KV, underlying source corpus, scratch, resident index, build peaks and staging). Note unrelated workloads and isolate GPU processes. Use the runtime's application counters for accepted/proposed tokens and committed output, not guesses from utilization.

![Application, host and GPU data accompany run metadata into a single reproducible evidence bundle.](_assets/tutorial/evidence-bundle.svg)

### 11.2 Separate measurement layers

From the project measurement protocol, distinguish:

| Layer | Includes |
|---|---|
| Kernel-only | Resident inputs/outputs, algorithm time |
| GPU API | Launch and synchronization |
| Upload + kernel | H2D plus device work |
| Round trip | H2D, kernel and D2H result |
| End-to-end serving | Scheduling, token proposal, verification, generation, all memory/communication |

A very fast search kernel can still lose on request latency. Conversely, a slower search may offer usable capacity if more historical data fits without exceeding the latency budget.

### 11.3 Make it a controlled experiment

Start at 1 request, prompt 1k / output 256. Use the same model and seed. Increase one variable at a time:

| Variable | Candidate test points |
|---|---|
| Historical corpus | 50k / 200k / 1M / 5M tokens (future proposer) |
| Context | 1k / 8k / 32k, where supported |
| Concurrency | 1 / 4 / 16 / 64 active requests (set slot count and context appropriately) |
| Draft budget | 4 / 8 tokens, where comparable and supported |
| Content | Novel/high-entropy, repeating code, agent loops, shared prefixes |
| Cache state | Cold and warm separately |

LLM serving comparisons must hold the target snapshot/tokenizer/settings fixed. Native suffix decoding already uses historical request corpora on supported vLLM versions; give both native and future ChromoFold equal authorized history when comparing mechanism speed. Separately test capacity at equal memory limits. Do not reuse target evaluation completions to build the proposer index.

Perform at least 20 warm repetitions of the selected comparable run configuration before publishing a headline, per P7. Include median, p5, p95, standard deviation and a stated confidence-interval method; include failed requests and retry status. Interleave modes when practical, and reset warm/cold state consistently. For sustained concurrency, measure fixed offered load or fixed latency objective, not only maximum burst throughput. The initial single run above is a smoke test, not a complete statistical evaluation.

### 11.4 Compare the results honestly

Use the included [benchmark record template](_assets/tutorial/benchmark-record.md) to capture environment, correctness and measurements. Blank fields are not passing metrics.

For example **only** (invented rates for explaining arithmetic):

```text
A standard inference:       100 tok/s
B strongest native control: 125 tok/s
Candidate C:                150 tok/s
C vs A: (150/100 - 1) = 50%
C vs B: (150/125 - 1) = 20%
```

The meaningful incremental gain above existing capability is 20% in this example, not 50%. If C consumes additional VRAM or worsens p95 latency, those trade-offs must be reported too.

![Correctness and matched controls precede a capacity or performance decision.](_assets/tutorial/decision-gates.svg)

Proposed preliminary experiment gates (set these before executing tests; they are not measured achievements):

- No incorrect greedy committed tokens or search-oracle violations, unauthorized corpus matches or silent fallbacks.
- A preliminary speed signal of at least 10% median committed decode throughput over the strongest **comparable** native control with at most 5% p95 latency regression, **or** a meaningful capacity improvement within the stated latency and memory limits.
- P10's decisive release proof remains real model useful capacity (larger batch or longer context in the same memory at equal-or-better latency, with output quality and navigability intact). A pure speed signal is not by itself the P10 release proof.

PASS requires executed evidence for that stage; FAIL is a correctness/claimed acceptance failure; INCOMPLETE is missing hardware, unsupported model, absent backend or missing evidence. A valid research experiment can show a negative speed result; publish it rather than inventing a win. The absence of a future C/D integration cannot count as a successful ChromoFold inference test.

**Checkpoint:** Your evidence is sufficient to reproduce the baseline and evaluate a candidate once the runtime patch exists.

---

## Lab 12 — Troubleshooting and diagnostic ladder

| Symptom | Check first | Corrective action |
|---|---|---|
| NVIDIA-SMI unavailable | Driver (Windows host on WSL) and GPU visibility | Repair driver/WSL support using official docs; continue CPU labs only if unavailable |
| NVCC not found | Installed toolkit and PATH | Install toolkit matching device/driver, add toolkit bin to PATH |
| Unsupported gpu architecture / no kernel image | ARCH, compiler supported target, actual visible device | Select correct target, use compatible toolkit, clean and rebuild |
| Incompatible CUDA driver/runtime | Driver, toolkit version, WSL host support | Follow NVIDIA compatibility matrix; do not blindly overwrite drivers |
| Link error -lcudart or libchromofold.so not found | CUDA_LIB, library directory, ldd output | Pass actual toolkit lib directory and rebuild, use correct rpath |
| Missing .cffm / .cfrw | Working directory, LAB paths, actual generated files | Rerun Lab 3 or use the appropriate generated fixture for same commit |
| Warp/Python module missing | Optional benchmark's fixture generator | Use native search labs; point PYTHON to existing compatible prototype venv only when required |
| Unexpected skip or mismatch in GPU output | Fixtures/version, actual device, benchmark row | Stop; regenerate matching fixture, verify single GPU before reporting timing |
| C query count differs | Raw-to-indexed sentinel mapping and same corpus | Confirm raw [0,1] maps to indexed [1,2], verify CPU oracle, ABI/fixture version |
| CUDA out of memory | Other processes, model size, actual KV and scratch budget | Start with smaller controlled workload; maintain identical settings in A/B comparisons |
| Unknown speculation option or unsupported model | Runtime commit/help, checkpoint model card | Use supported revision/config; label unsupported, never substitute an untracked backend |
| Draft speed worse / no proposals | Entropy, context overlap, acceptance, concurrency, proposal cost | Record negative result; profile; compare strong native control and match history |
| CPU host API slower than expected | Host copies, query batch, RRR decode cost | Time the four layers separately; test device-native path and CPU-native control |

Useful local diagnostics:

```bash
command -v nvcc
command -v nvidia-smi
nvidia-smi -L
ldd "$CF_ROOT/packaging/build/libchromofold.so"
git -C "$CF_ROOT" rev-parse HEAD
ls -lh "$LAB"
```

The [sovereign-os integration measurements](SOVEREIGN_SEARCH_INTEGRATION.md) already show that for an earlier GPU search workload, kernel decode rather than host marshalling dominated the latency floor. Do not assume every bottleneck is PCIe. The optional packaging launch-latency target isolates empty kernel launch and synchronization:

```bash
make -C "$CF_ROOT/packaging" ARCH="$ARCH" CUDA_LIB="$CUDA_LIB" \
  launch-latency | tee "$LAB/launch-latency.log"
```

This is not a substitute for timing realistic search or end-to-end inference.

---

## Lab 13 — The integration checkpoint (future work, not commands to run today)

By reaching here, you have proved engine/ABI correctness on your own hardware (if GPU labs passed), and obtained real native inference baselines. The next development chunk is intentionally narrow.

1. Extend [tools/build_index.cpp](../tools/build_index.cpp) with explicit external token ingestion and validated vocabulary, format and sentinel mapping; preserve synthetic mode.
2. Fix the synthetic draft-demo validation gaps (strict temporal/document boundaries, collision-safe keys, deterministic parity). Freeze an authorized historical corpus and separate held-out prompts/outputs.
3. Implement a standalone bounded speculative proposer using the public ABI or CPU-native FmIndex. Compare draft quality, coverage, latency and **total** memory to native controls before modifying the server.
4. Add the opt-in runtime proposer to a pinned llama.cpp or vLLM revision, with the target's existing verification/correction and KV rollback. Verify greedy token parity and supported sampling behavior. Keep errors separate from normal no-match abstention.
5. Run the C/D experiment arms against the same A/B controls, profile CPU vs GPU search, and decide on a real workload win.

Do not start by changing the native Bonsai or NVFP4 tensor kernels. Keep the search optimization orthogonal to model numerical format. A compressed expert memory hierarchy is a later research lane with different baselines. The existing [llama.cpp KV adapter](../integrations/llama.cpp/README.md) is not a speculative proposer, and the [real sovereign-os search path](SOVEREIGN_SEARCH_INTEGRATION.md) does not automatically add speculative decoding to a stock inference server.

Proposed flag names and pseudocode belong in the [integration strategy](INFERENCE_VALIDATION_GUIDE.md), not in the runnable exercises. When a patch lands, update this tutorial with the exact command and real acceptance record.

### Final acceptance checklist

- [ ] Source and runtime version identified; logs retained.
- [ ] CPU access/count/locate oracle passed.
- [ ] GPU access/rank and count/locate verified (or explicitly INCOMPLETE).
- [ ] Shared-library seams and GPU functional tests passed (or explicitly INCOMPLETE).
- [ ] Independent C count matches raw-token CPU sanity oracle.
- [ ] Synthetic draft scope and limitations understood.
- [ ] Native target baseline A and strongest supported control B recorded.
- [ ] Telemetry and reproducible comparison captured.
- [ ] Future C/D arms left blank until implemented and actually measured.
- [ ] No end-to-end ChromoFold acceleration claim without workload evidence.

**You have reached the end of the lab.** The intended outcome today is an independently verified engine on your hardware and a meaningful baseline against which the future integration can be judged. It is not a production deployment.

---

### Verification of this tutorial

The small CPU-only builder recipe was executed during authoring with G++ 14.2.0 on x86-64, against the repository source at commit 9523a7288261391b18cf4b50601afa872b25a1ac. Both CPU self-checks passed; the raw Python query count was 165 and the fixture sizes above were observed. CPU timing was deliberately not used as a performance headline. GPU, model downloads and live inference exercises need the reader's own CUDA hardware and compatible runtime; no additional GPU or LLM benchmark has been claimed by authoring this document.
