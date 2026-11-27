# Mamba-3 CPU decode — Project 1 bonus

**Individual submission · Siddharth Kumar · Roll no. 2023522**

For my LDLS Project 1 bonus, I evaluated the cost of rank-4 Mamba-3 decode on one laptop CPU core. My submission covers the C++ recurrence kernels, reference and graph checks, matched-state benchmarks, phase profiling, and interpretation of the results. The Mamba-3 equations and pinned PyTorch reference functions are credited to their upstream authors. The CPU kernels build on the earlier local implementation at commit `b83079a`. This repository contains my individual bonus submission. The separate group assignment is archived in [cpu-inference-gdn](https://github.com/secureswim/cpu-inference-gdn).

## Where to find my work

Start with the [four-page report](deliverables/Mamba3_Bonus_Report.pdf) for the argument and the [narrated presentation](deliverables/Mamba3_Bonus_Talk.pptx) for the ten-minute walkthrough. To inspect the result in code, follow one token from [the C++ step](src/mamba.cpp) through [the reference test](tests/check_mamba.py) to [the 36 measured timing samples](verification/latency.csv). The [timed presentation script](deliverables/PRESENTATION_SCRIPT.md) follows the nine slides. Paths in this guide start at the repository root.

| Question | Files to open | What to look for |
|---|---|---|
| How does a token advance the state? | [src/mamba.cpp](src/mamba.cpp) · [src/mamba.h](src/mamba.h) | `mamba_step` implements batch-one Mamba-2 and Mamba-3. For Mamba-3, follow phase rotation, the current and previous outer products, then gated readout. `scalar_row` and `avx_row` are the plain and SIMD paths. The header declares the interface used by the graph. |
| Where is the optional ggml integration? | [src/mamba_ggml.cpp](src/mamba_ggml.cpp) | The custom node packs a layer's inputs and state, calls the CPU kernel, and checks the graph result against direct execution for both ranks. |
| What builds and orchestrates the experiment? | [CMakeLists.txt](CMakeLists.txt) · [requirements.txt](requirements.txt) · [run.py](run.py) | CMake builds the native shared library and optional graph executable. Python dependencies and the end-to-end audit command are specified here. |
| How do inputs reach the native library? | [scripts/mamba_cpu.py](scripts/mamba_cpu.py) | Array shapes, seeded input construction, contiguous FP32 layout and Python-to-C++ bindings. |
| How is numerical correctness established? | [tests/check_mamba.py](tests/check_mamba.py) · [tests/check_identity.py](tests/check_identity.py) | The first advances native and upstream states independently for 1,000 changing tokens. The second checks that one active MIMO lane reproduces SISO, accounting for the rotation layout. |
| Which code is upstream? | [vendor/README.md](vendor/README.md) · [rotary reference](vendor/mamba3_mimo_rotary_step.py) · [state-update reference](vendor/mamba3_step_fn.py) · [license](vendor/LICENSE) | Exact upstream revision, functions called by the tests, and license. These files provide the independent numerical reference. |
| How was latency measured? | [scripts/benchmark.py](scripts/benchmark.py) · [scripts/verify_bench.py](scripts/verify_bench.py) · [native timed loop](src/mamba.cpp) | `benchmark.py` defines the shape, warm-up and calibration. `mamba_ring` times repeated native steps. The verification driver starts a fresh process per sample, pins the CPU and records power and peak working set. |
| How were bottlenecks and figures analyzed? | [scripts/profile_phases.py](scripts/profile_phases.py) · [scripts/summarize_audit.py](scripts/summarize_audit.py) · [scripts/plot_audit.py](scripts/plot_audit.py) | The profiler builds a separately timed kernel. The summary checks coverage, computes statistics and reads the laptop STREAM calibration bundled in this repository. The plotting script produces the figures used in this report. |
| Where are the numerical test results? | [verification/correctness.json](verification/correctness.json) · [verification/identity.txt](verification/identity.txt) · [verification/ggml.txt](verification/ggml.txt) | Per-case errors and tolerances, SISO-to-MIMO identity checks, and the maximum graph discrepancy at each rank. |
| Which measurements support the headline? | [verification/latency.csv](verification/latency.csv) · [verification/phases.csv](verification/phases.csv) · [verification/summary.json](verification/summary.json) | The first contains the final AC / Best performance samples. The second contains instrumented phase measurements. The JSON aggregates them and records the power checks. |
| Which figures and comparison run accompany the report? | [latency figure](verification/latency.png) · [profile and roofline figure](verification/profile-roofline.png) · [Balanced-mode timing CSV](verification/latency-balanced.csv) | The figures use the final verification run. The Balanced CSV is a separate comparison. |
| Where is the original experiment? | [RESULTS.md](RESULTS.md) · [original timing CSV](results/latency.csv) · [original parity results](results/mamba_correctness.json) · [original graph result](results/ggml.txt) · [original chart](results/latency.png) · [original plotting script](scripts/plot.py) | The earlier 25 November run is preserved so the reader can compare it with the later verification sweep. |

**To trace the 3.26× result:** In [verification/latency.csv](verification/latency.csv), select `layers=1`, `variant=3` and `simd=1`. Group by `rank` and average the three `us_per_layer_step` values in each group. Divide the rank-4 mean by the rank-1 mean **before rounding**. Repeat with `layers=64` to reproduce 2.90×. The 64-layer figure is time per layer step.


## Verification and submission

**Rank four took 3.26× as long as SISO with one reused layer (699 vs 215 µs), and 2.90× as long across 64 layers (662 vs 228 µs).** These figures come from the AC / Best performance sweep. The 1 MiB recurrent matrix is identical at both ranks. Four lanes add 24 KiB of auxiliary carry. The earlier sweeps also found a substantial penalty.

| Deliverable | What to open |
|---|---|
| Four-page project report | [Mamba3_Bonus_Report.pdf](deliverables/Mamba3_Bonus_Report.pdf). Hardware and protocol, equations and parity, results and cache experiment, phase profile and bandwidth ceiling. |
| Ten-minute recorded talk | [Mamba3_Bonus_Talk.pptx](deliverables/Mamba3_Bonus_Talk.pptx). Start **Slide Show → From Beginning** in desktop PowerPoint with sound on and timings enabled. Nine slides contain recorded synthetic narration, editable slides, speaker notes and automatic transitions totaling 600 seconds. I used the existing Project 1 slide theme. |
| Speaking script | [PRESENTATION_SCRIPT.md](deliverables/PRESENTATION_SCRIPT.md) contains the full first-person narration, slide headings and rehearsal timestamps. |
| Audited data | [36 raw timing rows](verification/latency.csv), [phase samples](verification/phases.csv), [aggregated results](verification/summary.json), [numerical checks](verification/correctness.json), [rank reduction](verification/identity.txt) and [ggml graph checks](verification/ggml.txt). |
| Prior run | [Original write-up](RESULTS.md) and [original raw timings](results/latency.csv). These are distinct runs. All report and talk headline numbers use the verification sweep. |

### Verified results and repeat ranges

| Kernel | Single-layer AVX2 µs, mean [min, max] | 64-layer AVX2 µs, mean [min, max] | Dominant FLOP / logical byte | Auxiliary carry per layer |
|---|---:|---:|---:|---:|
| Mamba-2 | 155 [151, 157] | 171 [169, 173] | 0.61 | 0 KiB |
| Mamba-3 SISO | 215 [205, 233] | 228 [225, 233] | 1.07 | 18 KiB |
| Mamba-3 MIMO, rank 4 | 699 [643, 801] | 662 [642, 681] | 2.98 | 42 KiB |

The raw CSV also contains the scalar timings, per-case process peak working set, array bytes, eligible power mode and AC observations. The maximum working set across measured benchmark processes was **123.50 MiB**. The complete peak of the separate PyTorch correctness process was outside this measurement. The [separate AC / Balanced sweep](verification/latency-balanced.csv) gave 3.50× and 3.38×. The archived AC run gave 2.85× and 3.24×. Use the full three-observation ranges and the per-run ratios when discussing repeatability. [Audit chart](verification/latency.png)

### Strict match against the assignment

| Brief item | Audit finding and evidence |
|---|---|
| Mamba-3 discretization and complex state update | Equation 5 / Proposition 1 of the paper maps to the native decay and previous/current coefficients. Accumulated-angle rotations of real pairs implement the rotary contribution. Source review can verify the mathematics; the historical order of reading and coding cannot be verified. [Paper §3.1](https://arxiv.org/html/2603.15569v1#S3.SS1) · [kernel](src/mamba.cpp) |
| Official reference on CPU, one recurrent layer | Executed the unmodified PyTorch reference function bodies extracted from the two pinned upstream files. Both tracked Git blobs match the upstream revision. Dense projections and normalization sit outside the tested operator. [Reference checks](tests/check_mamba.py) · [source provenance](vendor/README.md) |
| SISO in plain C++ and SIMD; tolerance for 1,000 steps | Passed for both implementations across changing inputs and aligned/tail dimensions. Native state and reference state advance separately. Tolerances are absolute 2e-5 and relative 2e-4. [Error records](verification/correctness.json) |
| Rank-4 MIMO tested in the same way | Passed at the benchmark shape and small shapes. An additional rank-lane identity test checks the correspondence between the two rotation layouts. [Rank check](tests/check_identity.py) |
| Matched-state timings and arithmetic intensity for all three operators | Timed scalar and AVX2 paths with 16 × 128 × 128 FP32 state elements. Intensity is **analytically estimated** using logical bytes and dominant FLOPs. No hardware-counter measurement of actual FLOPs/DRAM bytes was made. [Timing and intensity CSV](verification/latency.csv) |
| Numerical conclusion about MIMO | The opening paragraph gives both latency ratios. The three-repeat SISO and MIMO ranges are disjoint within each regime. No model-quality comparison was performed. |
| Optional ggml graph | Two ranks, 1,000 iterations each; graph outputs and packed next states exactly matched direct calls. The comparator checks finiteness before computing maximum error. [Graph source](src/mamba_ggml.cpp) · [fresh result](verification/ggml.txt) |
| Public checkpoints and synthetic data | Public 187M SISO and MIMO checkpoints exist. The audited benchmark uses synthetic projected tensors. No checkpoint-backed run or perplexity result is claimed; the brief explicitly permits random weights when checkpoints are unavailable, so a strict reading leaves that qualification open. [SISO model](https://huggingface.co/state-spaces/mamba3-siso-187m) · [MIMO model](https://huggingface.co/state-spaces/mamba3-mimo-187m) |
| Memory, repeat count and laptop hygiene | 36 isolated processes; 12 cases × 3 repeats. CPU 0 is a P-core logical processor. All 36 samples began and ended on AC power with Best performance active. The pre-sample check found recognized browser or IDE processes in 0 of 36 samples. Paging was not monitored continuously. [Hardware](results/hardware/hardware.txt) |
| Profiling, bandwidth prediction, own experiment | Measured native phase times in a separate instrumented build, used the laptop's one-worker STREAM Triad data for a bandwidth-only ceiling, and varied state reuse with fixed work. The hardware snapshot and STREAM calibration were copied from the Project 1 laptop measurements. The fresh bonus profile uses scoped timers; OS sampling evidence belongs to Option 5. [Profile and bandwidth chart](verification/profile-roofline.png) · [STREAM data](results/hardware/stream_raw.csv) |
| Common Project 1 plots, report, shared PARAM Rudra run | The base project supplies [decode/prefill length sweeps](https://github.com/secureswim/cpu-inference-gdn/blob/eb1a7c83a8e7b0778a548a225ff0e734a33b1e34/output/plots/length_sweeps.png), [thread scaling](https://github.com/secureswim/cpu-inference-gdn/blob/eb1a7c83a8e7b0778a548a225ff0e734a33b1e34/output/plots/thread_scaling.png), [operator breakdown](https://github.com/secureswim/cpu-inference-gdn/blob/eb1a7c83a8e7b0778a548a225ff0e734a33b1e34/output/plots/operator_breakdown.png), [roofline](https://github.com/secureswim/cpu-inference-gdn/blob/eb1a7c83a8e7b0778a548a225ff0e734a33b1e34/output/plots/roofline.png) and [shared-node evidence](https://github.com/secureswim/cpu-inference-gdn/tree/eb1a7c83a8e7b0778a548a225ff0e734a33b1e34/results/param-rudra/186891/). The stored base evidence passed its validator, including 120 GDN and 72 STREAM rows. These are **Option 5** measurements. The bonus delivers a single-thread, batch-one decode study. |
| Common slide layout | My recording uses the existing Project 1 slide dimensions, theme and visual conventions. An independently identified instructor template was unavailable for comparison. |

### Repeat the audit

From the repository root on an AVX2/FMA x86-64 machine, put GCC, CMake and Ninja on PATH and install the Python dependencies. The ggml preparation command needs Git and downloads the pinned source on its first run.

```sh
python -m pip install -r requirements.txt
python scripts/prepare_ggml.py
python run.py --audit --ggml --cpu 0
```

This builds the native library and graph, checks correctness and rank reduction, records one timing sample per fresh process, runs the separate phase-timing build, validates the raw rows, and regenerates the audit plots. It replaces files under `verification/`; the original `results/` benchmark is preserved in audit mode. Omit `--ggml` for the core operator checks on a standalone build. Use an eligible P-core ID for your machine. The runner currently targets GCC on x86-64 with AVX2+FMA.

To inspect the delivered evidence without rerunning the benchmark:

```sh
python scripts/summarize_audit.py
python scripts/plot_audit.py
```

`summarize_audit.py` checks sample coverage, validates state dimensions and reference tolerances, calculates mean, sample SD and range, compares the two numerical records and reads the project's one-worker STREAM data. Phase instrumentation is confined to a separate build. Its channel-loop group includes the recurrence, readout, skip, gate and mixing. For a single layer that group accounted for **84.6%** in SISO and **94.4%** in rank four. The estimated bandwidth ceiling is STREAM bytes/s divided by logical bytes/step. Its residual covers cache behavior, arithmetic, reductions and other overhead; the residual alone cannot identify the limiting resource.

## Reproduce the original benchmark

Run from this directory. Install CMake, Ninja, GCC and Python with NumPy, CPU PyTorch, psutil and matplotlib. The recorded run used GCC 13.2, Python 3.11, NumPy 2.4.6, PyTorch 2.9.1+cpu, psutil 7.2.2 and matplotlib 3.11.2. On Windows, put MinGW GCC and its runtime DLLs on PATH.

| Command | Purpose |
|---|---|
| `python run.py --cpu 0` | Build, validate, benchmark and plot. Choose a performance-core logical ID appropriate to your machine. |
| `python run.py --cpu 0 --ggml` | Also build and check the optional ggml graph using the source prepared by [scripts/prepare_ggml.py](scripts/prepare_ggml.py). All build outputs go under this bonus directory. |
| `python tests/check_mamba.py` | With the library already built, check the native implementation against upstream PyTorch at every step. |
| `python tests/check_identity.py` | Check the rank-one reduction using one active lane and the corresponding rotary-coordinate permutation. |

The stretch build expects the ggml source from llama.cpp revision `8bb3cf0d216a5ae48360179f2931daf284be4d01` under `build/vendor/ggml`. For offline graph setup, run `python scripts/prepare_ggml.py --local-source /path/to/llama.cpp` against a Git checkout containing that revision. The default build needs no ggml, model download, GPU or network connection once dependencies are installed.

## What one step measures

Inputs start after dense projection, B/C normalization and bias, and activation of the time step and trapezoid gate. The kernel advances the rotary phase, rotates B and C over half the real-valued state coordinates, updates the recurrent matrix, reads it out, applies the skip and SiLU gates, and mixes rank outputs. SISO rotates adjacent coordinates. MIMO pairs coordinates from opposite halves. The CPU test runs the pinned upstream rotary and recurrence reference functions via AST extraction to avoid loading GPU modules. See [upstream provenance](vendor/README.md).

For each head let α = exp(A Δt), β = (1 − λ) Δt α, and γ = λ Δt. Each rank lane projects the current and previous value vector using the same learned input mixing weights. The recurrent update scales the old matrix by α and adds two sums of outer products. The current values and rotated keys carry coefficient γ, and the previous values and previous rotated keys carry coefficient β. Each output lane reads this common updated matrix through its rotated query. Increasing rank adds outer products and readouts while keeping the matrix dimensions fixed. It also increases the size of the previous-key buffer. The Mamba-2 baseline uses its single current outer product and skips the rotary and previous-token work.

## Method and interpretation

- Deterministically seeded synthetic FP32 inputs. Correctness checks vary inputs at each of 1,000 consecutive steps, use a float64 upstream recurrence with the upstream rotary reference, and check output, recurrent matrix, previous key/value and phase where applicable. Tolerances are absolute 2e−5 and relative 2e−4. State sizes 16, 30 and 128 cover both aligned vectors and scalar tails.
- The benchmark fixes 16 heads, 128 value channels and 128 state coordinates. One recurrent matrix takes 1 MiB. The large working set cycles through 64 independent layers, each with its own state, projected inputs and scratch. Timings use fixed per-layer inputs and evolving states. These are operator measurements; whole-model throughput would include projections and other layers.
- Native timed loops use a single thread, two warm-up rounds, a calibration run, and approximately 0.4 seconds per sample. Three repeats use a deterministic shuffled case order. Initialization, Python dispatch and allocation are outside timed loops. The plot shows mean and min/max.
- Estimated arithmetic intensity divides dominant state-update/readout FLOPs by logical tensor bytes for a step. For H heads, P channels, N coordinates and rank R, the FLOP model is HPN(3+6R) for Mamba-3 and 5HPN for Mamba-2. It excludes elementwise setup, nonlinearities and mixing. Bytes include a read and write of the state plus logical inputs, auxiliary carry and output. Scratch, register/cache reuse, actual memory-controller traffic and instruction counts are outside this estimate.
- The ggml stretch uses a custom CPU graph node with packed tensors. Its 1,000-step test at each rank compares the full packed result with direct calls. The graph's packing and copy overhead are excluded from native benchmark timings.

See [measured results](RESULTS.md), [raw timings](results/latency.csv), [reference errors](results/mamba_correctness.json) and [graph checks](results/ggml.txt). Kernel and validation code build on the earlier local Project 1 experiment at commit `b83079a`. The separate bonus build adds a dedicated Mamba-2 path, a native rotating-layer benchmark, and the rank-reduction check.
