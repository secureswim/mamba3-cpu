# Mamba-3 CPU decode | Presentation script

**Siddharth Kumar (2023522) · Individual LDLS Project 1 bonus · 10 minutes**

The time ranges follow the deck’s automatic slide transitions. For a live presentation or a personal recording, mute the embedded narration and use the first-person text below.

## Slide 1 · 0:00–1:05 · What does rank four cost on a laptop CPU?

I am Siddharth Kumar, roll number two zero two three five two two. This is my individual Project One bonus submission. The question behind this project is whether a state space model can do more useful work per token without paying much more time on a laptop. I study one layer of Mamba three. The simplest version uses a single input and output lane. The more expressive version uses four.

Both update a recurrent matrix of the same size. On this laptop, the four lane version took about 3.26 times as long per step. That is the answer for my implementation and shape. To explain this result, I separate the amount of state from the number of operations performed on that state. I will show how I checked the update against the authors' reference, how I measured its cost, and which conclusions survive a second benchmark run.

## Slide 2 · 1:05–2:07 · One token updates one fixed-size matrix

Imagine that the layer has already read a long prefix. Everything needed by this operator for the next token is held in a matrix and several short auxiliary vectors. The first term of the update decays the old matrix. The next two terms insert information from the current token and the previous token. A learned trapezoidal gate controls the balance. The time step affects both the decay and those two weights.

Another part of the computation accumulates a phase. Rotating pairs of real coordinates implements the complex rotation without storing complex numbers in the main matrix. After updating that matrix, the kernel takes a dot product with the query, adds the skip connection and applies the output gate. This is exactly where my timer stops. Dense model projections and token generation would add work outside this boundary.

## Slide 3 · 2:07–3:06 · Four lanes share one recurrent state

A lane is an input and a corresponding readout of the shared state. In rank four, each lane contributes a different outer product. Each lane also reads the updated matrix with its own query, and the four gated outputs are mixed together. There are still sixteen heads and one hundred twenty eight value channels per head. The matrix occupies exactly one mebibyte at either rank.

A smaller detail matters here. The complete carried state is slightly larger for rank four because the next token needs four previous keys. That auxiliary carry rises from eighteen to forty two kibibytes. The Mamba two baseline uses the same main matrix dimensions, but its simpler update has one current outer product. Matching dimensions, precision, and thread count makes these timings interpretable.

## Slide 4 · 3:06–4:14 · The reference advances independently

One matching output at a single step gives very little assurance about a recurrent model. A small error in the carried state can affect later outputs. The upstream reference and my native implementation therefore advance independently for a thousand consecutive steps. Keys, queries, values, gate inputs, time steps and rotation inputs vary throughout the test. I compare the output and state at every step. I also check the previous key, previous value and accumulated phase where applicable.

The reference recurrence uses double precision. Its rotary function follows the upstream implementation. Both source files matched their Git blob identifiers at the pinned upstream revision. The full check includes a width of thirty, which leaves a remainder after eight wide vector operations. That case exercises the scalar tail. The largest output difference across Mamba three was less than half a millionth.

## Slide 5 · 4:14–5:29 · How one timed sample is collected

The machine is a Core Ultra nine, with six performance cores among its sixteen physical cores. I pinned the benchmark to one logical processor on a performance core. Each benchmark sample uses a preallocated set of buffers, two warm up rounds, and a calibration run before timing. Python prepares the data, but the clock measures the native loop. I tested two working sets. In the first, the same layer is visited repeatedly. In the second, the loop visits sixty four independent layers before returning to the first.

Those matrices alone occupy sixty four mebibytes, beyond the reported last level cache. This changes reuse distance without changing the work for one layer. The audit used a fresh process for every sample to measure its peak working set. All thirty six audit samples began and ended on AC power. I also checked the Windows power setting before and after every sample. All thirty six samples ran in Best performance mode.

## Slide 6 · 5:29–6:37 · Rank four costs more in both working sets

Here are the measurements on AC power with Best performance selected. For a single reused layer, the vectorized Mamba two update took 155 microseconds. Mamba three with one lane took 215. Rank four took 699. With sixty four layers, those means became 171, 228, and 662 microseconds. Absolute timings varied.

For example, rank four in the one layer case ranged from 643 to 801 microseconds. Even the fastest of those repeats was above the slowest single lane repeat. The archived run and a separate Balanced power mode run also found a substantial penalty. Comparing the runs gives me confidence in the direction of the result. Three repeats do not establish a precise difference between the two cache regimes.

## Slide 7 · 6:37–7:46 · Where the extra time goes

I instrumented a second build to find out which section grew. The timer around the channel loop includes the recurrent update, its dot products, gating and output mixing. That loop accounts for about 85 percent of the instrumented single lane step and 94 percent at rank four. The other main section copies the keys and queries, rotates them and computes coefficients. It accounts for 15 percent at rank one and about 5 percent at rank four. The smaller share does not by itself imply that rotation got faster.

The denominator changed. Arithmetic intensity helps explain the direction. The estimated dominant work per logical byte rises from about one to about three. I used a logical tensor traffic model. Actual instructions, cache misses and memory controller traffic would require separate hardware counters. The phase percentages locate the cost within this implementation.

## Slide 8 · 7:46–8:52 · A bandwidth ceiling leaves a large gap

A simple roofline calculation asks what speed would be possible if streaming the modeled bytes were the only cost. The same laptop's one worker STREAM Triad results give about twenty three point seven six gigabytes per second. Divide that by the estimated bytes moved for one layer step. At rank four the result is roughly ten thousand steps per second. The reciprocal of the measured sixty four layer latency gives about 1510.

This gap is informative, but it does not identify a single hardware bottleneck. The estimate treats a stream of logical tensor bytes as if it came from memory at the STREAM rate. Meanwhile the real kernel performs arithmetic, horizontal reductions, nonlinear gates, and accesses data through several cache levels. A bandwidth figure alone cannot capture all of those effects. My timing and phase evidence are more direct than the roofline model.

## Slide 9 · 8:52–10:00 · What the evidence supports

For the optional integration test, I wrapped the native kernel as a custom CPU node in a small ggml graph. Its next state and outputs matched direct calls for a thousand steps at both ranks. I also checked that a rank four kernel with only one active lane reproduces single lane behavior when the rotary coordinate layouts are aligned. Together these tests cover the equations and the graph wiring. They answer different questions.

Public single and multi lane checkpoints exist, but I used deterministic synthetic tensors, so this study establishes operator correctness and speed. It does not measure perplexity or answer quality. The reproducible conclusion is narrow and useful. On this laptop, at this state size, four lanes keep the main matrix fixed and add a substantial per token latency penalty. The raw samples, source revision, tolerances and rerun instructions accompany the report.
