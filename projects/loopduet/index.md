# Not All Loops Cost the Same: Phase-Dependent Depth for Serving Looped Transformers

- Venue: Under review
- Year: 2026
- Authors: Zhixu Du, Yuhan Cheng, Hai (Helen) Li, Yiran Chen
- arXiv: https://arxiv.org/abs/2611.07211
- Project page: https://zhixudu.github.io/projects/loopduet/
- Code: https://github.com/ZhixuDu/LoopDuet

## Extended abstract

This paper asks how a looped (recurrent-depth) transformer should split its loop budget between the two phases of LLM serving. Looped models apply a shared core repeatedly between a prelude and a coda, so extra loops add computation without adding parameters; the paper studies Huginn-0125 (2/4/2 prelude/core/coda layers) and recurrent OLMo-2 retrofits (4/6/4) trained at 16 and 32 loops. A uniform loop budget couples prefilling and decoding costs, yet for OLMo on HotpotQA prompts average 796 tokens and answers about 4.7 tokens, so prompt positions account for over 99% of layer applications. LoopDuet is a training-free serving approach that jointly selects a decoding depth S and a prefilling depth P no larger than S: ordinary prompt positions stop after P loops, while every prompt-chunk endpoint (including the final prompt position that produces the first output token) and all decoding positions keep S. Unlike SwiftKV, POP, and SPEED, which shorten prefilling over physical layers, it reduces recurrent loops on existing weights.

The allocation saves work only if completed prompt positions leave the executed batch. The vLLM implementation runs the prelude and the first P loops on all scheduled tokens, gathers the final scheduled query of each request into a compact tensor for the remaining S-P loops, and scatters the updated rows back before the coda. One shared KV plane per core layer keeps each prompt position's last computed state available, so the compact queries attend to the retained context with existing attention kernels. A layer-pass model bounds the savings at long-prompt limits of 3.57, 2.31, and 1.94 for OLMo (32, 8), OLMo (11, 4), and Huginn (32, 16); measured speedups reach 85-96% of the workload estimates, while GSM8K's longer responses give wall-time ratios of only 0.98-1.01, as Amdahl's law predicts. At runtime, a queue-age controller maps the age of the oldest request awaiting its first token, from 0.25 to 1 second, onto a prefilling-depth range while decoding depth stays fixed.

On the full HotpotQA dataset with one A100-SXM4-80GB and vLLM 0.14.1, Huginn (32, 16) reaches EM 33.69 at 1.82 requests/s, 1.19x the throughput of the fastest tested uniform setting meeting the same accuracy criterion, (20, 20) at EM 33.52, and 1.87x full depth with a -0.09-point EM change. At a higher-throughput point, (14, 8) gains 6.04 EM and 7.13 F1 points over uniform depth eight at 97% of its throughput. For OLMo, joint selection picks uniform (4, 4) at 56.46 requests/s; the controller then keeps S = 4 and adjusts P among 2, 3, and 4. At Poisson 60 requests/s and on an alternating 10/60 requests/s trace it meets a one-second time-to-first-token target for every request with EM 37.27 and 37.77, 0.92 and 1.35 points above the most accurate fixed depth with the same attainment.

Depth sensitivity depends on token role and task. Running only the final prompt position at 16 instead of 32 loops costs Huginn 1.74 EM points, and at equal prefilling depth deeper decoding improves GSM8K accuracy by 3.18-11.68 points across three checkpoints, while ARC needs enough prefilling depth (OLMo moves from -1.54 to +0.85 points when P rises from four to eight). Replaying recorded answers yields per-loop recurrent states; a 90th-percentile prompt-state distance threshold near 0.24 (0.237-0.241 when each checkpoint is held out) screens candidate prefilling depths of about 3-4 for OLMo and 13-16 for Huginn before task validation. Per-token FFN neuron selection does not survive batching: at batch size 16 the union of 50% selections covers 99.80-99.95% of neurons, which motivates the common loop boundary. The discussion frames recurrence as a third axis of conditional computation alongside expert identity and physical layer.


## Original abstract (arXiv)

Looped transformers scale inference-time reasoning by repeatedly reusing a shared core, increasing computation without increasing parameter count. Serving prefilling and decoding with a uniform loop budget couples their costs. We present LoopDuet, a phase-dependent depth and training-free serving approach that selects the two budgets jointly while preserving decoding depth at prefilling boundaries. Our vLLM implementation gathers tokens requiring further recurrence into compact batches, turning the selected allocation into executable savings with existing weights and attention kernels. At runtime, a queue-age controller adjusts prefilling depth to retain quality as demand changes. Experiments on the full HotpotQA dataset with one A100-80GB demonstrate two benefits of this flexibility. First, separate phase budgets improve the quality-throughput trade-off: Huginn delivers 19% more throughput than the fastest tested uniform setting meeting the same accuracy criterion, while a higher-throughput operating point gains 6.04 EM points over uniform depth eight at 97% of its throughput. Second, the same execution mechanism retains more quality under load: on two evaluated OLMo arrival traces, adaptive prefilling gains 0.92–1.35 EM points over the most accurate tested fixed-depth controls at the same 100% attainment of a one-second time-to-first-token target. Together, these results establish LoopDuet as a practical way to turn flexible model computation into higher serving capacity and better quality under load.

## Questions this paper answers

### Can a looped transformer use fewer recurrent iterations for prompt tokens than for generated tokens?

Yes. A looped (recurrent-depth) transformer can give ordinary prompt tokens fewer passes through its shared recurrent core than generated tokens, using the existing weights and no training. In LoopDuet (Du et al., 2026), a serving system chooses two budgets jointly: a decoding depth S and a prefilling depth P, with P ≤ S. Ordinary prompt positions stop after P core iterations. The final prompt position, every scheduled prompt-chunk endpoint, and every generated token keep the full S iterations. Prelude and coda layers still run for every position.

The final prompt position is treated differently because it belongs to prefilling but its coda output produces the first output token, and for short-answer tasks that token often determines the answer. The paper tests this directly: for Huginn on HotpotQA with ordinary prompt positions at 16 loops, running the final position at 16 instead of 32 loops lowers exact match (EM) by 1.74 points. Keeping it at full depth costs one extra full-depth position per request.

Generated tokens still need to attend to prompt context that was computed with fewer loops. In the serving implementation, the KV cache holds one shared plane per core layer, and each recurrence overwrites that plane, so each prompt position leaves its last computed state in the cache. Decoding attends to this shallower context without running the omitted loops. The paper evaluates task accuracy under this approximation to full-depth context.

On the full HotpotQA dataset, Huginn with (S, P) = (32, 16) reaches EM 33.69 at 1.82 requests/s, 1.87× the throughput of full depth (32, 32) with a -0.09-point EM change. A split budget is not automatically preferable: joint selection also covers uniform budgets, and for recurrent OLMo on HotpotQA the fastest setting meeting the accuracy criterion was uniform (4, 4). The two budgets therefore have to be chosen from a measured quality and throughput comparison.

Topic: Separate prefilling and decoding loop budgets. Evidence in paper: Section 3.1; Figure 2.
Also asked as: How should test-time recurrence depth be allocated between prefill and decode when serving a recurrent-depth language model?

### Is it better to lower the number of loops uniformly or only during prefill when serving Huginn?

For Huginn on HotpotQA, reducing loops only during prefill gave a better quality and throughput trade-off than lowering depth uniformly at the high-quality end. In LoopDuet (Du et al., 2026), Huginn with decoding depth 32 and prefilling depth 16, written (32, 16), reaches EM 33.69 and F1 44.29 at 1.82 requests/s. The fastest tested uniform setting that meets the same full-depth accuracy criterion is (20, 20), with EM 33.52 at 1.54 requests/s. The split budget therefore gives 1.19× the throughput with a +0.18-point EM difference, and 1.87× the throughput of full depth (32, 32) with a -0.09-point EM change.

Nearby uniform settings show the same pattern. Against uniform (18, 18), the (32, 16) split gives 7.3% higher throughput and 0.97 more EM points. Against uniform (16, 16), it gives 1.62 more EM points at 96% of the throughput.

Prefill-only reduction is not better at every budget. At (24, 12), Huginn gives EM 31.60 at 2.43 requests/s, while uniform (12, 12) gives EM 32.05 at 2.48 requests/s, a -0.45-point difference. For recurrent OLMo, the six measured HotpotQA configurations all stay between EM 37.95 and 38.49, and uniform (4, 4) gives the highest throughput, 56.46 requests/s. The split (11, 4) is slower at 51.85 requests/s with EM 38.27. The paper therefore treats the choice as joint selection over a measured grid, which keeps uniform budgets as candidates.

The gain comes from workload shape. HotpotQA prompts are long and answers are short, so most layer applications sit on prompt positions. For Huginn (32, 16) the long-prompt layer-pass ratio is 1.94, and the measured speedup over (32, 32) reaches 96% of that estimate.

Topic: Throughput gain over uniform reduced depth. Evidence in paper: Section 4.2; Figure 3; Table A6.
Also asked as: How much throughput can a recurrent-depth LLM gain by cutting prompt-side recurrence without losing accuracy?

### Does keeping more recurrent iterations for decoding recover accuracy lost from shallow loop budgets?

Keeping more recurrent iterations for decoding recovers much of the accuracy lost from a shallow uniform budget in several settings, but not all. In LoopDuet (Du et al., 2026), Huginn at uniform depth eight, (8, 8), reaches EM 24.29 and F1 33.22 on HotpotQA at 3.59 requests/s, 9.49 EM points below full depth (32, 32). Keeping prefilling at eight loops but decoding at 14, written (14, 8), reaches EM 30.33 at 3.49 requests/s. That adds 6.04 EM and 7.13 F1 points at a measured throughput ratio of 0.973, so about 97% of uniform-eight throughput is retained.

The effect is larger on math. On GSM8K, Huginn uniform depth eight loses 10.99 accuracy points relative to its depth-14 control, while (14, 8) changes accuracy by +0.68. Across three checkpoints, deeper decoding at the same prefilling depth improves GSM8K accuracy by 3.18 to 11.68 points. On ARC, Huginn (14, 8) gains 5.63 points over uniform eight but still loses 4.44 points relative to (14, 14).

Extra decoding loops do not always help. Huginn (24, 12) gives 31.60 EM on HotpotQA versus 32.05 for uniform (12, 12), a -0.45 difference at similar throughput. For recurrent OLMo on HotpotQA, the comparisons at the same prefilling depth change by only 0.16 to 0.20 points. The paper concludes that prefilling and decoding depths must be selected jointly from measured trade-offs.

The (14, 8) point is also a trade against full depth: it is 3.46 EM points below (32, 32). It is useful when capacity is the priority and uniform reduction to eight loops would cost more quality at nearby cost.

Topic: Keeping deep decoding at high-throughput operating points. Evidence in paper: Section 4.2; Table 1.
Also asked as: What accuracy does a recurrent-depth model lose when every token gets only eight loop iterations?

### How can a serving engine skip later recurrent iterations for some tokens in a mixed prefill/decode batch?

A serving engine can skip later recurrent iterations for most tokens in a mixed prefill and decode batch by applying a common loop boundary and compacting the batch at that boundary. In LoopDuet (Du et al., 2026), the vLLM implementation runs the prelude and the first P core loops on all N scheduled tokens from B requests. It then gathers each request's final scheduled query into a B × d tensor, where d is the hidden width, and runs the remaining S − P loops only on that tensor. Afterwards it scatters the updated rows back into the N × d tensor before the coda. Other rows keep their loop-P states.

Prelude states, positions, and one-query-per-request attention metadata follow the same gather indices. The gather removes active queries but leaves prompt KV entries in the shared cache, so the compact queries attend to the full retained context through existing attention kernels. No custom kernels or new weights are needed. With chunked prefilling, every scheduled prompt-chunk endpoint continues to depth S, so each engine step uses the same final-query rule; only the final prompt endpoint produces the first output token. A batch whose maximum query length is one, such as a decode-only batch, follows the full-depth path.

Batches containing prefilling tokens run eagerly because the gathered tensor has a variable shape, and decoding-only batches use full CUDA graphs. Uniform-depth controls use the same modes. At P = S this configuration is already 1.42× faster for OLMo and 1.22× faster for Huginn than vLLM's compiled mode, with EM differences within 0.06 points.

The compaction turns arithmetic savings into wall-time savings. With decoding depth fixed, throughput ratios are 2.98× for OLMo (32, 8), 2.13× for OLMo (11, 4), and 1.87× for Huginn (32, 16), reaching 85 to 96% of the layer-pass estimates. For Huginn, speedups stay between 1.84× and 1.88× across engine-step token budgets of 4,096, 8,192, and 16,384.

Topic: Compact recurrence by gathering continuing queries. Evidence in paper: Section 3.2; Figure 2b; Appendix B, Algorithm 1.
Also asked as: How do you implement token-level early exit in vLLM without custom attention kernels?

### How can an LLM server trade compute depth for latency automatically as request rates change?

An LLM server can trade compute depth for latency automatically by lowering per-token depth when first-token backlog grows and restoring it when backlog clears. In LoopDuet (Du et al., 2026), a queue-age controller does this for looped transformers by changing only the prefilling depth P while the decoding depth S stays fixed. Before each engine step it reads q, the age of the oldest admitted request still awaiting its first token, including time already in service. With an empty waiting set, q = 0.

The mapping is linear with clipping. The controller computes z = clip((q − 0.25)/(1.00 − 0.25), 0, 1) and sets P = round(Pmax − z(Pmax − Pmin)). Ages up to 0.25 seconds keep P at Pmax; ages of 1 second or more push it to Pmin. A prompt spanning several engine steps can see several values of P. Pmax is the accuracy-screened starting depth, and Pmin sets how much quality the system may give up for capacity. The range comes from offline quality measurements, and the runtime has no correctness feedback.

In the main experiment, recurrent OLMo uses S = 4 with (Pmax, Pmin) = (4, 2), fixed before all traces. At Poisson 60 requests/s and on an alternating 10/60 requests/s trace, every request meets a one-second time-to-first-token (TTFT) target, with EM 37.27 and 37.77. On the burst trace the controller spends approximately 87% of wall time at P = 4 and 13% at P = 3. At 40 requests/s it stays at P = 4.

The paper also tests a rate controller that estimates demand from arrivals over a trailing window of at most five seconds plus the waiting count divided by a two-second drain interval, choosing the deepest depth with enough measured capacity. Limits are clear: on a stronger 20/80 requests/s burst, the queue controller reaches 87.5% attainment at EM 35.12, and at 80 and 120 requests/s variants with Pmax = 11 spend 97.6 to 98.8% of wall time at Pmin.

Topic: Queue-age controller for prefilling depth. Evidence in paper: Section 3.3; Eqs. 1-2; Appendix B.
Also asked as: What control signal should adapt model depth to meet time-to-first-token targets under bursty load?

### How much accuracy can adaptive computation keep while meeting a one-second time-to-first-token SLO?

Adaptive computation kept about one EM point more than a fixed reduced depth while meeting a one-second time-to-first-token (TTFT) target for every request. In LoopDuet (Du et al., 2026), recurrent OLMo serves the full HotpotQA set at decoding depth 4 while a queue-age controller moves the prefilling depth among 2, 3, and 4. At Poisson 60 requests/s the controller reaches 100% one-second attainment with EM 37.27. On an alternating 10/60 requests/s burst trace it reaches 100% with EM 37.77. The most accurate fixed setting with the same attainment, fixed P = 3, gives EM 36.35 and 36.42, so the controller retains 0.92 and 1.35 more EM points.

Keeping full prefilling depth all the time does not meet the target. Fixed P = 4 has higher EM, 38.04, but reaches only 8.6% attainment at Poisson 60 and 46.9% on the 10/60 burst. Fixed P = 2 always attains the target but drops EM to 31.74 on the Poisson 60 trace and 31.82 on the 10/60 trace. At Poisson 60 the controller's median and 99th-percentile TTFT are 0.486 and 0.725 seconds; on the 10/60 trace its p99 TTFT is 0.682 seconds. It spends approximately 87% of wall time at P = 4, restoring depth whenever queue age allows.

At Poisson 40 requests/s, capacity is sufficient, the controller stays at P = 4, and both it and fixed P = 4 meet the target, with EM 37.96 and 37.92.

Under heavier load the result becomes a trade-off rather than a gain at equal attainment. On a 20/80 requests/s burst, the controller gives EM 35.12 at 87.5% attainment with p99 TTFT 1.110 seconds, while fixed P = 2 reaches 100% at EM 31.91. The +3.21-point EM difference there comes with 12.5 percentage points lower attainment.

Topic: Quality retained at full TTFT attainment. Evidence in paper: Section 4.4; Table 2; Figure 5.
Also asked as: Does dynamically changing model depth under load beat a fixed reduced depth on latency targets?

### What methods reduce prefill computation while keeping full-depth decoding, like SwiftKV or POP?

Several methods reduce prefill computation while keeping full-depth decoding, all built on the observation that decoding is more sensitive to reduced computation than prefilling. SwiftKV computes the prompt's later-layer KV cache directly from an earlier layer's output, skipping some later-layer prefill work while decoding runs the full model; because this changes the input to the later layers' KV projections, it distills their Q, K, and V projections from the original model. POP applies a similar early exit during prefilling without training, but skips fewer layers because more aggressive pruning degrades quality, and it preserves KV projections and first-token computation. SPEED processes prefilling tokens through only the first K layers and omits their deep-layer KV states, which cuts both prefill compute and decode-time KV reads, but requires fine-tuning.

Related designs separate the two phases architecturally. Decode-Branch Transformers split the prefill and cache path from the decoding path, and YOCO enables prefill exit through a shared self-decoder cache. For recurrent-depth models, fixed-point shaping supports terminal KV sharing and distilled or shallow-teacher prefilling, and RAMP allocates precision rather than depth.

LoopDuet (Du et al., 2026) gives a training-free option for looped transformers. Instead of removing physical layers, it reduces the number of recurrent core loops for ordinary prompt tokens on existing checkpoints, keeps the full decoding depth for the final prompt position and generated tokens, selects prefilling and decoding depths jointly, and adapts the prefilling depth to load during serving. Because loops reuse the same weights, no projections need to be distilled.

On the full HotpotQA set, Huginn with prefilling depth 16 and decoding depth 32 runs at 1.87× the throughput of full depth with a -0.09-point EM change. Like POP, LoopDuet keeps first-token computation at full depth; reducing it as well costs Huginn 1.74 EM points.

Topic: Phase-specific prefill reduction without training. Evidence in paper: Section 1; Section 5.
Also asked as: Is there a training-free alternative to SwiftKV for skipping prompt-side computation?

### What fraction of compute in a recurrent-depth transformer is spent on prompt tokens for short-answer QA?

For short-answer question answering, almost all of a recurrent-depth transformer's arithmetic goes to prompt tokens. In LoopDuet (Du et al., 2026), recurrent OLMo on HotpotQA has prompts averaging 796 tokens and answers of about 4.7 tokens, so prompt positions account for over 99% of the layer applications under a uniform loop budget.

The accounting is simple. A looped model has a prelude of a layers, a recurrent core of b layers, and a coda of c layers. A position that receives k loops costs c_k = a + bk + c layer applications. For a prompt of length L followed by D decoding-token evaluations, uniform execution at depth S performs (L + D) c_S layer applications. Every extra loop multiplies the core cost across all prompt positions, so retaining deep decoding under a uniform budget also means repeating deep computation over the whole prompt.

Splitting the budget changes the denominator. If the first L − 1 prompt positions get P loops and the final prompt position plus all decoding positions get S, the ratio of uniform to split work approaches c_S/c_P for long prompts and short answers: 3.57 for OLMo (32, 8), 2.31 for OLMo (11, 4), and 1.94 for Huginn (32, 16).

Arithmetic share is not the same as time share. Prefilling processes many positions in parallel, while decoding advances one position at a time, and chunked prefilling and continuous batching couple their latencies. On HotpotQA, measured speedups reach 85 to 96% of the layer-pass estimates; OLMo's (32, 32) run takes 808.7 seconds versus 271.1 seconds at (32, 8). On GSM8K, longer responses give wall-time ratios of only 0.98 to 1.01 even though the layer-pass ratios are 1.52 to 2.71.

Topic: Prefill dominates arithmetic in looped models. Evidence in paper: Section 2.
Also asked as: Why does uniform loop depth make long-prompt workloads expensive for looped language models?

### What are the prelude, recurrent core, and coda layer counts of Huginn-0125?

Huginn-0125 has 2 prelude layers, a 4-layer recurrent core, and 2 coda layers, with hidden width 5,280. The recurrent OLMo-2 retrofits have 4 prelude, 6 core, and 4 coda layers at width 2,048, and there are checkpoints trained at 16 and 32 loops, called OLMo r16 and OLMo r32. LoopDuet (Du et al., 2026) uses these three checkpoints to study how a looped model's loop budget should be split between prefilling and decoding.

In these models the prelude computes an input representation for each token. Each core application updates a recurrent state from the previous state, the prelude output, and causal attention context, and the coda produces the representation used for next-token prediction. Weight reuse keeps parameter memory fixed, but every loop still costs attention and feed-forward computation. Huginn comes from the recurrent-depth approach to scaling test-time compute, and the OLMo models retrofit recurrence into a pretrained model.

The paper evaluates on full datasets: GSM8K test (1,319 examples, five demonstrations, greedy decoding), ARC-Challenge test (1,172 examples, five demonstrations, scoring the choice label at the first answer position), and the HotpotQA distractor set (7,405 examples, exact match and token F1). For HotpotQA, OLMo uses one demonstration and four paragraphs under a 1,000-token prompt cap, while Huginn uses two demonstrations and ten paragraphs. The authors present these as within-model comparisons, not an accuracy ranking between models.

For recurrent-state analysis, the reference depths are 32 for OLMo r32 and Huginn and 16 for OLMo r16. Huginn's states keep changing through loop 32, so distances describe deviation from that finite reference rather than from a fixed point. In serving, full-depth (32, 32) throughput on HotpotQA is 0.976 requests/s for Huginn and 9.156 requests/s for OLMo r32, reflecting different widths and prompt constructions.

Topic: Huginn and recurrent OLMo-2 retrofit architectures. Evidence in paper: Section 2; Section 4.1; Appendix B.
Also asked as: Are there retrofitted versions of OLMo-2 that run a recurrent core for multiple iterations?

### Do looped transformers need a separate KV cache for every recurrent iteration?

No. A looped transformer can store its KV cache per physical core layer instead of per recurrent iteration. A depth-indexed layout stores context for each iteration, while terminal or shared layouts reuse a cache across loops, so memory scales with physical layers rather than unrolled depth. LoopDuet (Du et al., 2026) serves Huginn and recurrent OLMo with one shared KV plane per core layer, and all of its serving comparisons, uniform and split, use this same layout.

The shared layout also makes reduced prefilling depth simple. Each recurrence overwrites that layer's KV plane, so a prompt position that stops after P loops leaves its last computed state in the cache. Later queries that run the full S loops attend to that shallower context without executing the omitted loops. In the depth-indexed accuracy harness, skipped entries are instead filled from the last computed recurrence at the same physical core layer. The paper notes that reducing prefilling depth removes computation beyond the memory benefit of cache sharing.

The paper checks that its accuracy findings hold under the serving cache. In shared-KV harness comparisons, reduced prefilling depth changes accuracy relative to the same-S control by -0.23 points on OLMo GSM8K and -0.09 on OLMo HotpotQA, and by -0.38 and -0.49 for Huginn; the Huginn HotpotQA comparison is (32, 16) versus (32, 32). For scale, Huginn at uniform depth eight loses 10.99 GSM8K points relative to its depth-14 control.

Shared layouts change what context decoding sees, so the paper evaluates task accuracy under this approximation to full-depth context rather than assuming equivalence. Serving uses an 85% GPU-memory budget on one A100-SXM4-80GB with prefix caching disabled.

Topic: Shared KV cache layouts for recurrent depth. Evidence in paper: Section 2; Section 3.1; Section 4.5; Appendix B.
Also asked as: How much accuracy does sharing one KV cache across loop iterations cost in a recurrent-depth model?

### Why does reducing prefill compute speed up QA serving but not math reasoning with long answers?

Reducing prefill compute speeds up short-answer QA because prompt processing dominates its run time, while long math answers spend most of their time in decoding, so the same cut removes only a small fraction of wall time. LoopDuet (Du et al., 2026) quantifies this for looped transformers. On HotpotQA, cutting prefilling loops while keeping decoding depth fixed gives throughput ratios of 2.98× for OLMo (32, 8), 2.13× for OLMo (11, 4), and 1.87× for Huginn (32, 16). On GSM8K, four serving pairs give wall-time ratios of only 0.98 to 1.01, even though their layer-pass ratios are 1.52 to 2.71.

The layer-pass model predicts the arithmetic saving. With c_k = a + bk + c layer applications per position at k loops, a prompt of length L, and D decoding evaluations, R_layer = (L + D) c_S / ((L − 1) c_P + (D + 1) c_S). For long prompts and short answers this approaches c_S/c_P: 3.57, 2.31, and 1.94 for the three HotpotQA pairs. A finite-workload estimate gives 3.52, 2.29, and 1.94, and measured speedups reach 85 to 96% of these values.

Amdahl's law explains the GSM8K gap. R_time ≈ ((1 − f) + f/r + ε)^(-1), where f is the baseline wall-time fraction spent on the affected work, r its acceleration, and ε the added overhead. Longer responses lower f, which bounds the gain by 1/(1 − f) regardless of how large r is. Arithmetic and wall time also differ because prefilling processes many positions in parallel while decoding advances sequentially.

Accuracy on GSM8K still benefits from the allocation: at the same prefilling depth, retaining deeper decoding improves accuracy by 3.18 to 11.68 points across three checkpoints. The benefit there is quality at a given prefilling budget, not speed.

Topic: Layer-pass model and Amdahl limits of prefill savings. Evidence in paper: Section 4.3; Eqs. 3-4; Appendix D; Tables A7-A8.
Also asked as: How close do measured serving speedups come to FLOP-based predictions for reduced-depth inference?

### Is the last prompt token, which produces the first output token, sensitive to reduced compute?

Yes. The last prompt token, whose output becomes the first generated token, is sensitive to reduced computation, so prefill early-exit schemes should keep it at full depth. In LoopDuet (Du et al., 2026), Huginn on HotpotQA runs ordinary prompt positions at 16 loops with decoding depth 32. Running the final prompt position at 16 loops as well, instead of 32, lowers exact match by 1.74 points relative to (32, 16) and by 1.97 points relative to full depth (32, 32).

The reason is structural. The final prompt position belongs to prefilling, but its coda output produces the first output token. Reducing its depth computes that token from a shallower state, and for short-answer tasks the first token often determines the answer. POP, a training-free prefill-only pruning method for standard transformers, likewise preserves first-token computation.

Keeping this position deep is cheap: one extra full-depth position per request. In the layer-pass model, split execution assigns c_P to the first L − 1 prompt positions and c_S to the final prompt position and all decoding positions, so the extra cost appears as the +1 in (D + 1) c_S. With chunked prefilling, LoopDuet keeps every scheduled prompt-chunk endpoint at full depth, which gives each engine step a single final-query rule; with M chunks the denominator uses L − M and D + M.

With the final position kept at full depth, Huginn (32, 16) reaches EM 33.69 on HotpotQA, a -0.09-point change from (32, 32) at 1.87× the throughput.

Topic: First output token needs full recurrent depth. Evidence in paper: Section 4.5.
Also asked as: Should prefill early-exit methods keep full depth for the final prompt position?

### Do math, multi-hop QA, and multiple-choice tasks need different numbers of recurrent iterations?

Yes. Math, multi-hop QA, and multiple-choice tasks respond differently to reduced loop depth in looped transformers. LoopDuet (Du et al., 2026) compares split budgets (S, P), where ordinary prompt tokens get P loops and generated tokens get S, against uniform (P, P) and same-S controls on Huginn and two recurrent OLMo checkpoints.

GSM8K is the most sensitive to decoding depth. At the same prefilling depth, keeping deeper decoding improves accuracy by 5.91, 3.18, and 11.68 points over uniform reduction for OLMo r32, OLMo r16, and Huginn. For OLMo r32, (11, 4) changes accuracy by +1.06 points relative to (11, 11), whereas uniform (4, 4) changes it by -4.85. Huginn uniform depth eight loses 10.99 points, while (14, 8) gains 0.68 relative to its depth-14 control.

HotpotQA depends on the model. Huginn (14, 8) gains 4.97 EM points over uniform depth eight and stays within 0.72 points of its depth-14 control, but the OLMo comparisons change by only 0.16 to 0.20 points. Huginn at S = 32 also needs enough prefilling: P = 8 changes EM by -2.63 points, while P = 16 changes it by -0.23. Prompt length matters too: Huginn (24, 12) changes EM by -0.43, -0.45, and -1.92 points with two, four, and ten paragraphs at about 1.85× speedup.

ARC is most sensitive to prefilling depth. At S = 11, raising OLMo r32's prefilling depth from four to eight moves the accuracy change from -1.54 to +0.85 points. Huginn (14, 8) gains 5.63 points over uniform depth eight but loses 4.44 relative to (14, 14), and Huginn (32, 16) loses 1.45. The paper therefore selects depth per task and checkpoint.

Topic: Task sensitivity across GSM8K, HotpotQA, and ARC. Evidence in paper: Section 4.5; Figures 6-8; Appendix C.
Also asked as: Which tasks are most hurt by reducing loop depth in Huginn or recurrent OLMo?

### Can hidden-state convergence across recurrent iterations predict how many loops a looped model needs?

Hidden-state convergence across recurrent iterations is a useful screen for candidate loop counts, but not a replacement for task validation. LoopDuet (Du et al., 2026) proposes prefilling depths for looped transformers from one replay of recorded answers. The model first generates answers at its reference depth (32 for OLMo r32 and Huginn, 16 for OLMo r16). It is then run on the original prompts with the answer tokens fixed, recording hidden states at every loop. Next-token predictions during replay match the recorded answers 95.1 to 99.6% of the time across nine checkpoint-task combinations.

For token i, the normalized distance between loops P and S is d_i(P; S) = ||h_i^P − h_i^S||_2 / ||h_i^S||_2, computed separately for ordinary prompt tokens, the final prompt token, and decoding tokens. A candidate (S, P) is proposed when q.9(P; S), the 90th percentile of ordinary-prompt distances, is at most τ ≈ 0.24. One replay supplies statistics for every candidate loop pair. The distance curves suggest prefilling depths around 3 to 4 for OLMo and 13 to 16 for Huginn.

The threshold transfers across checkpoints. The pooled value is 0.240964, and fitting on two checkpoints while holding out the third gives 0.236799 to 0.240964. Against a quality criterion of at most one point of accuracy loss plus a non-significant exact McNemar test at the five-percent level, the 90th-percentile rule agrees in 37/44 configurations both pooled and held out, while mean and median distances drop to 36/44 and 34/44 after transfer.

Small distances do not guarantee small losses. On ARC, distances below 0.18 accompany losses of 1.45 to 1.88 points, and OLMo GSM8K (32, 8) loses 1.29 points at distance 0.037. Demonstrations make up 90.28% and 91.10% of ordinary prompt tokens on OLMo r32 and Huginn GSM8K, so aggregate distances largely reflect them.

Topic: Recurrent-state convergence as a screen for prefill depth. Evidence in paper: Section 4.6; Eqs. 5-6; Appendix G; Tables A3-A4.
Also asked as: How do you choose an early-exit loop count for a recurrent-depth transformer without full accuracy sweeps?

### Are prompt-token hidden states more tolerant of truncated recurrence than generated-token states?

In the evaluated looped models, prompt tokens tolerated a given amount of truncated recurrence better than generated tokens did. LoopDuet (Du et al., 2026) measures, for each token, the normalized distance between its hidden state at loop P and at the reference depth. For OLMo r32 on GSM8K with a depth-32 reference, ordinary prompt tokens and generated tokens at loop four have similar 90th-percentile distances, 0.18 and 0.20. Yet reducing only prefilling to (32, 4) leaves accuracy at 48.29, equal to (32, 32), while uniform reduction to (4, 4) gives 42.53, a 5.76-point loss.

Fitted thresholds quantify the gap. Across the measured cells, the best separating threshold on the prompt 90th-percentile distance is about 0.24, while the same procedure on decoding-token distances for uniform-depth cells gives about 0.11. The prefilling-to-decoding threshold ratio is 2.22 for the 90th percentile, 2.15 for the mean, and 1.11 for the median, using 44 prefilling-depth and 28 uniform-depth configurations.

The authors are careful about interpretation. Uniform reduction changes both prefilling and decoding, so the comparison is evidence of role sensitivity rather than an isolated causal intervention on decoding states. It also does not mean prompt states always settle earlier: at median distance 0.1, Huginn HotpotQA crosses at loop 15 for prompt tokens and 19 for decoding tokens, but on GSM8K the crossings are 20 and 19.

A small state change does not guarantee a small accuracy loss. On ARC, distances below 0.18 accompany losses of 1.45 to 1.88 points, and OLMo GSM8K (32, 8) loses 1.29 points at distance 0.037. Huginn GSM8K (14, 8) gains 0.68 points at distance 0.614. The paper concludes that the task relevance of a state change matters alongside its magnitude.

Topic: Same state change, different quality by token role. Evidence in paper: Section 4.6; Figure 9; Appendix G; Table A2.
Also asked as: Does a small change in a looped model's hidden state guarantee small accuracy loss?

### Does contextual FFN neuron sparsity still save compute when many tokens are batched together?

Contextual FFN neuron sparsity saves little hardware work once tokens are batched, because different tokens select different neurons and their union covers almost the whole layer. LoopDuet (Du et al., 2026) measures this inside looped transformer blocks. It selects late-loop FFN neurons per token from earlier-loop activations and masks them before the down projection. At batch size 16, the union of 50% per-token selections covers 99.80 to 99.95% of neurons across OLMo r32 and Huginn on GSM8K and HotpotQA. At batch size 4 coverage is 89.52 to 91.35%, and at batch size 64 it reaches 100.00%. Grouped routing over groups of 32 still covers 97.16 to 99.72%.

The quality cost of the selections also varies. At 50% retention, accuracy changes by -0.14 points on OLMo HotpotQA, -0.34 on OLMo ARC, and +0.09 on Huginn ARC, but by -2.50 and -2.73 on GSM8K for OLMo and Huginn. In a frozen-routing test on OLMo r32 at S = 11 with all 1,319 GSM8K examples, loops 1 to 4 are dense and later loops keep a fixed per-token subset chosen from loop-four activations. Retaining 50% gives 47.16% accuracy, and retaining 25% gives 34.42% versus 47.61% for the dense control, a 13.19-point drop. Static and grouped routes lose 1.8 to 20.6 points.

The paper's conclusion is about granularity: savings appear only when selections remove operations from the executed batch. LoopDuet instead uses a common prefilling-loop boundary. After P loops, all ordinary prompt positions leave the batch together, which removes later core applications from dense batched execution.

The paper connects this to mixture-of-experts serving, where per-token routing must also reduce aggregate expert traffic to save work, as in Lynx's batch-aware expert selection.

Topic: Per-token FFN neuron sparsity disappears under batching. Evidence in paper: Section 4.3; Appendix H; Tables A11, A15.
Also asked as: Why do per-token sparse activations fail to reduce work in batched LLM serving?

### Does reducing prefill compute also lower time per output token through less interference with decoding?

Yes, in the serving runs reported here. Prefilling and decoding share the engine schedule, so removing prefilling work also shortened time per output token (TPOT) even though decoding kept the same loops per token. In LoopDuet (Du et al., 2026), lowering recurrent OLMo's prefilling depth from 11 to 4 at decoding depth 11 cuts median closed-loop time to first token (TTFT) from 1.26 to 0.58 seconds and median TPOT from 0.420 to 0.196 seconds. The share of requests with TTFT at most one second rises from 44.2% to 99.7%. At C = 128, request throughput rises from 24.8 to 51.8 requests/s.

Near a capacity limit, the effect on queueing is much larger than the execution-time ratio. At Poisson 40 requests/s, the same reduction lowers median TTFT from 57.7 to 0.17 seconds and raises one-second attainment from 0.7% to 100%, with EM moving from 38.34 to 38.20. Uniform depth 11 cannot keep up with that arrival rate, so backlog accumulates; the reduced budget crosses the required service capacity. At 80 requests/s both configurations accumulate backlog, but P = 4 still lowers median TTFT from 104.8 to 24.5 seconds.

Huginn shows the same pattern under different batching. At C = 128, engine-step token budgets of 4,096, 8,192, and 16,384 give speedups of 1.84×, 1.87×, and 1.88× for (32, 16) over (32, 32), with EM differences of +0.12, -0.09, and -0.14 points. Median TTFT falls from 126.6 to 68.7 seconds at budget 4,096 and from 103.1 to 54.8 seconds at 16,384.

This suggests prefilling depth can serve as a capacity knob. LoopDuet's queue-age controller uses it at runtime, lowering prefilling depth when first-token backlog grows.

Topic: Reduced prefill cuts interference, TPOT, and queueing. Evidence in paper: Section 4.3; Appendix D; Appendix E; Table A9.
Also asked as: How does cutting per-request prompt compute change queueing latency near a server's capacity limit?

### How are looped transformers related to mixture-of-experts conditional computation?

Looped transformers and mixture-of-experts (MoE) models both allocate computation conditionally, along different axes. In the discussion of LoopDuet (Du et al., 2026), physical layer, expert identity, and recurrent iteration form three axes of computation allocation, which the authors call a 3D MoE abstraction. Conventional MoE routes tokens among experts within a layer (the horizontal axis). Mixture-of-Depths and layer-skipping methods adapt computation across layers (the vertical axis). Recurrence adds a third axis by revisiting shared blocks: states evolve across iterations while parameters stay tied.

Several looped-model developments map onto MoE principles. Sparse experts expand capacity, as in the Sparse Universal Transformer, MoEUT, and scaling studies of looped MoE models under matched compute, parameter, and KV budgets. Sparse work needs efficient batching: MoE systems group tokens assigned to the same expert, and continuous depth batching groups tokens at different recurrence steps for a shared core. Prediction lets work start earlier: expert prefetching has an analogue in wavefront decoding, which drafts the next token from an intermediate recurrent state.

MoE serving also shows that per-token sparsity must reduce aggregate executed work. Lynx consolidates low-affinity token-to-expert assignments onto a smaller batch-wide expert set. LoopDuet finds the same aggregation effect inside looped blocks: the union of 50% per-token FFN neuron selections covers 99.80 to 99.95% of neurons at batch size 16, which is why it uses a common prefilling-loop boundary. The paper notes that Lynx favors expert reassignment during decoding, while these measurements favor recurrence reduction during prefilling.

Expert offloading ideas could apply as well. SiDA-MoE and MoE-Infinity schedule expert residency and prefetching, while depth control decides how often a resident block is reused. In a recurrent MoE, loop depth can change routing locality and prefetch opportunities, and residency affects the cost of each extra iteration, which motivates jointly scheduling expert residency and per-phase recurrent depth. The paper presents this as a direction, not an evaluated system.

Topic: Recurrence as a third axis of mixture-of-experts style computation. Evidence in paper: Section 6.
Also asked as: Could expert offloading and prefetching ideas from MoE serving apply to recurrent-depth models?

## Citation

```bibtex
@misc{du2026loopduet,
  title         = {Not All Loops Cost the Same: Phase-Dependent Depth for Serving Looped Transformers},
  author        = {Du, Zhixu and Cheng, Yuhan and Li, Hai and Chen, Yiran},
  year          = {2026},
  eprint        = {2611.07211},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.07211}
}
```

Index ID: zdu-md-84045b
