# Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models

- Venue: Preprint
- Year: 2026
- Authors: Zhixu Du, Yuhan Cheng, Hancheng Ye, Dongting Li, Mingyuan Ma, Hai (Helen) Li, Yiran Chen
- arXiv: https://arxiv.org/abs/2612.46794
- Project page: https://zhixudu.github.io/projects/rolm/
- Code: https://github.com/ZhixuDu/ROLM

## Extended abstract

This paper asks how to make long-context decoding fast for looped (recurrent-depth) language models, which run one block of layers many times per token. Every loop attends to the context, so every loop reads the whole key-value cache again: Huginn-0125, with 32 loops of a 4-layer block and 55 heads of dimension 96, reads 10.8 GB of keys and values per generated token at a 4,000-token context, and with 64 requests on an A100 these reads take 82% of a decode step (488 of 595 ms). The study uses the layout in which all loops share one cache written by each token's last loop; under exact attention it is within noise of a per-loop cache on Huginn, OLMo-2, and Llama-3.2 (at most 0.7 points, smallest p = 0.24) and needs 1/R of the memory. Because the cached keys and values do not change between loops, one read could serve them all, yet frozen reuse of an early read drops Huginn on RULER from 61.7% to 49.3%.

ROLM (Read Once, Loop Many) treats chunks of the distant context as the experts of a mixture-of-experts layer: attention is a mixture of chunk outputs, weighted by a softmax over one log-mass per chunk, the router. Keeping the output and refreshing the weight restores passkey accuracy (71.0%), while keeping both gives 37.0%. At a read, a fused Triton kernel stores every chunk's output, log-mass, and log-mass gradient in one pass at 1.05x the time of a FlashAttention read; later loops update each log-mass with one dot product, re-read only the top chunk, and compute 64 near tokens exactly. Proposition 1 bounds the log-mass error by the squared spread of score changes inside a chunk over 8 and the output error by (tanh(ρ/4) + tanh(ρ²/32))·V. The query of a token settles, and the error after a read depends on the loop of the read, not its age (15% after loop 2, 0.2% after loop 16), so ROLM reads at loops 1, 8, and 16 of 32, with 128 chunks, no training, and no calibration.

In vLLM 0.14.1 on one A100-80GB, ROLM cuts a Huginn decode step with 64 requests at 3.7K context from 595 to 180 ms (3.3x) with all 32 loops while attention moves 15% of the bytes; the speedup reaches 4.4x at 32K on Recurrent-Llama-3.2 and 1.7x at 128K on Dory2.0-4B, and an extra loop costs 3.7 ms instead of 18.0 ms. On the same 16-bit cache, WISE and FlashLoop take 362 and 363 ms per step at comparable RULER accuracy (62.2% and 61.4% against 61.5%). Across Huginn, Recurrent-OLMo-2 (4 to 32 loops), Recurrent-Llama-3.2, and Dory2.0-4B on GSM8K, HotpotQA, LongBench-E, RULER, passkey retrieval, and LongBench v2, ROLM stays within one point of exact attention with no significant change, and on LongBench v2 at up to 128K tokens it gives the same answer word for word on 96% of 503 questions.

The paper also maps the alternatives. Ten exact loops take 199 ms per step, longer than 32 loops with ROLM, and with 10 loops for the prompt too, variable tracking falls from 44.5% to 14.9%; yet the same 10 loops let Huginn find 99.8% of passkeys against 70.4% with 32, so depth needs differ by task, and ROLM makes every depth cheap (99 ms per step at 10 loops). StreamingLLM-style windows collapse RULER to 9.3%, and frozen reuse starts the right number and then drifts, losing 35 of 500 single-needle answers. Ablations show that the router, not the top-chunk re-read, carries the accuracy (KL 50 against 0.37 × 10⁻³). The discussion suggests that looped architectures could separate reading the context from weighing it, with a few loops that read and many that route.


## Original abstract (arXiv)

Looped language models reuse one block of layers many times per token, and every loop reads the whole key-value (K/V) cache again. At a 4K context, a model with 32 loops reads 11 GB to generate one token, and with 64 concurrent requests these reads take 82% of a decode step. The cached keys and values do not change between loops, so one read could serve them all. Reusing an early read as it is, however, loses 12 of 62 points on RULER, a long-context benchmark. We find that what the context says can be reused across loops, as long as the weight of each part follows the query. We propose ROLM (Read Once, Loop Many), which treats chunks of the context as the experts of a mixture-of-experts layer. In 3 of 32 loops all experts run, which is enough because the query of a token changes little after the first loops. The other loops run the router, one dot product per chunk, and the single expert that the router trusts most. ROLM needs no training and no calibration. In vLLM, it cuts the memory traffic of attention to 15% and makes decode steps 3.3× faster on Huginn, and 1.7× faster on Dory2.0-4B at 128K context. The gain grows with the context and the number of loops. On the same cache, FlashLoop and WISE, two published methods for looped models, take twice as long per step at comparable accuracy. Across four model families and six benchmarks, ROLM stays within one point of the accuracy of exact attention, and no difference is significant.

## Questions this paper answers

### Why is decoding slow for looped language models at long context?

Looped language models decode slowly at long context because every loop attends to the context, so every loop reads the whole key-value (K/V) cache again. Du et al. (2026) quantify this for Huginn-0125, which runs a 4-layer block 32 times per token with 55 heads of dimension 96 in 16-bit precision. Generating one token at context length N reads R·L·N keys and as many values per head, where R is the number of loops and L the number of looped layers. For Huginn this comes to 10.8 GB at N = 4,000.

Each cached element is used by a single query, about one floating-point operation per byte, so the time of these reads is set by memory bandwidth and not by compute. On an A100 with 64 concurrent requests, the K/V reads take 54% of a decode step at 1K context, 71% at 2K, and 82% at 3.7K, which is 488 of the 595 ms step. Everything else, including all feed-forward layers, takes 107 ms. The share grows with the context and the batch.

The reads look redundant. While a token loops, the keys and values of all earlier tokens stay fixed in a cache shared by the loops, and only the query changes. On Huginn the query moves by 19% of its length between loops 5 and 8 and by less than 2% between loops 13 and 20, so the later loops read the same 338 MB of cache again and again for almost the same answer. The loops still matter: with 10 instead of 32 loops, Huginn loses 30 points on RULER variable tracking.

This is the cost that ROLM (Read Once, Loop Many) removes. It keeps all 32 loops, reads the whole context in three of them, and moves 15% of the bytes of exact attention, which cuts the 64-request step at 3.7K context from 595 to 180 ms. With ROLM, attention takes 73 of the 180 ms, 15% of the 488 ms that exact attention spends.

Topic: K/V cache re-reads dominate looped decoding. Evidence in paper: Section 2; Figure 1; Appendix D.
Also asked as: How much memory bandwidth does attention use when a recurrent-depth model runs many loops per token?

### Can attention over chunks of a long context be treated as a mixture-of-experts layer with a router?

Yes. Cut the distant context into G chunks of consecutive tokens. Attention over all keys equals a weighted sum of the attention output of each chunk plus the output of the near tokens, and the weights are a softmax over one number per chunk, its log-mass, the logarithm of its summed exponential scores. Du et al. (2026) read this as a mixture-of-experts layer: each chunk is an expert that contributes its output, and the softmax over log-masses is the router. Running the experts means reading all distant keys and values. Running the router takes G + 1 numbers.

ROLM (Read Once, Loop Many) uses this split in looped language models. At a read, it runs all experts with the query q0 of that loop and stores each chunk's output and log-mass, plus the gradient of the log-mass, which is the attention-weighted mean of the chunk's keys divided by √d. The pass that computes the output already has these weights and keys at hand, so the gradient costs one more weighted sum and no extra read. In later loops, ROLM updates each log-mass to first order, one dot product per chunk, and reads the chunk with the largest updated log-mass again, so its output and log-mass are exact. The near tokens, the first 4 (attention sinks) and the most recent 60, are computed exactly at every loop.

This is top-1 routing: the expert that matters most runs at every loop, and all others contribute the output of their last run. The method needs no training and no calibration. With 32 loops it reads the whole context three times, at loops 1, 8, and 16, that is, at the first loop, after a quarter, and after half of the loops. It uses 128 chunks, about 30 tokens per chunk at 4K context, and a read stores 3% of the size of the cache on Huginn.

The analogy also explains the savings. A mixture-of-experts model saves compute because its router decides which experts run. ROLM saves K/V reads in the same way, because the router runs at every loop with only its top expert. For 32 loops at a 4,000-token context, attention moves 15% of the bytes of exact attention: 9% for the three reads, 2% for the near tokens and the top chunks, and 4% for the stored outputs and gradients.

Topic: Attention over context chunks as a mixture of experts. Evidence in paper: Section 3.1-3.3; Equations 3-6; Algorithm 1.
Also asked as: How can a looped model reuse one attention read across many loop iterations without retraining?

### How much faster can long-context decoding of a looped language model get in vLLM?

Du et al. (2026) report that ROLM makes long-context decode steps of looped models several times faster in vLLM without removing any loops. On Huginn-0125 with 64 concurrent requests at 3.7K context on one A100, a decode step takes 595 ms with exact attention and 180 ms with ROLM, 3.30× faster, with all 32 loops in place. Attention moves 15% of the bytes and takes 15% of the time of exact attention.

The gain follows the share of time that goes into K/V reads, so it grows with the context and with the number of requests. On Huginn with 64 requests, the speedup is 1.63× at 1.0K context and 2.34× at 2.0K, and with 128 requests 2.02× and 2.95×. Recurrent Llama-3.2 with 32 loops accepts longer prompts than Huginn, and its speedup rises from 1.92× at 3.7K to 2.71× at 8K, 3.58× at 16K, and 4.42× at 32K, where a step drops from 570 to 129 ms. At 8K, ROLM and exact attention both find 80.4% of 500 passkeys.

Dory2.0-4B mixes attention with linear recurrent layers and runs 4 loops, so ROLM reads the context once, at the first loop. With 16 requests, a step drops from 90.1 to 52.7 ms at 128K context (1.71×), from 53.1 to 35.6 ms at 64K (1.49×), and from 25.7 to 23.4 ms at 16K (1.10×).

With prompt processing included, which ROLM leaves unchanged, and 256 generated tokens per request, throughput on Huginn rises 1.6×, from 61.2 to 98.8 tokens per second, and 1.3× to 1.4× on Llama-3.2. The speedup also grows with the number of loops, to 3.9× at 64 loops on Huginn.

Topic: 3.3x faster decode steps in vLLM. Evidence in paper: Section 4.3; Figure 4; Tables 9 and 10.
Also asked as: Can a recurrent-depth LLM keep all its loops and still decode several times faster at long context?

### Does reusing attention across loop iterations hurt accuracy on long-context benchmarks like RULER?

Du et al. (2026) evaluate ROLM on four families of looped models: Huginn-0125 (3.5B parameters, 32 loops), Recurrent-OLMo-2 at 4, 8, 16, and 32 loops, Recurrent-Llama-3.2 at 32 loops, and Dory2.0-4B with 4 loops. Across GSM8K, HotpotQA, LongBench-E, RULER at 4K, passkey retrieval, and LongBench v2 at up to 128K tokens, ROLM stays within one point of exact attention in every cell, none of its changes is significant under paired tests, and its largest loss is 0.4 points.

On the 13 RULER tasks, Huginn reaches 61.5% with ROLM and 61.7% with exact attention, while frozen reuse of the same reads drops to 49.3%. On Llama-3.2, ROLM scores 37.7% against 37.6% and stays within 0.7 points of exact attention on all 13 tasks. Passkey retrieval is unchanged, at 70.4% on Huginn and 97.8% on Llama-3.2. On Dory2.0-4B, ROLM scores 89.9% on GSM8K against 90.3% and 37.4% on LongBench v2 against 37.2%. On LongBench, ROLM changes no task by more than 0.6 points on either model.

The task-level comparisons hold as well. RULER and LongBench give 42 comparisons of ROLM with exact attention by task on Huginn and Llama-3.2, and no difference is larger than 0.8 points. Three have p < 0.05, and none is significant after a Bonferroni correction for 42 tests (smallest corrected p = 0.07). On Huginn GSM8K, ROLM writes the same text as exact attention for 71% of the problems, while two runs of exact attention with different batching agree on 66%.

All evaluations use full test sets and greedy decoding: 1,319 GSM8K problems, 7,405 HotpotQA questions, 2,174 LongBench-E examples, 6,500 RULER examples, 500 passkey prompts, and 503 LongBench v2 questions. Every comparison with exact attention is paired example by example, with the exact McNemar test for right-or-wrong tasks and the Wilcoxon signed-rank test for graded tasks.

Topic: Accuracy kept across four looped model families. Evidence in paper: Section 4.2; Tables 1, 2, 12, 14; Appendix G.
Also asked as: Which looped language models has cross-loop attention reuse been tested on, and with what accuracy?

### How do FlashLoop and WISE compare for speeding up attention in looped transformers?

Du et al. (2026) run WISE and FlashLoop, two published methods for looped models, in the same vLLM engine on the same 16-bit Huginn cache, with their published settings for Huginn and with batched kernels tuned like those of ROLM. At comparable accuracy on RULER, 62.2% for WISE and 61.4% for FlashLoop against 61.5% for ROLM, a decode step with 64 requests at 3.7K context takes 362 and 363 ms, against 180 ms for ROLM. WISE and FlashLoop move 52% and 50% of exact attention's bytes, ROLM 15%.

The methods spend their reads differently. WISE reads everything in its first 12 loops and afterwards only the key blocks that hold 95% of the attention at loop 12, so it moves 3.4 times the bytes of ROLM. It also changes the model: it gains 3.3 points on common words and loses 2.6 on variable tracking (both p < 0.001), and 69% of its RULER answers are word for word those of exact attention, against 84% for ROLM and 88% for FlashLoop. Compared directly, WISE scores 0.7 points above ROLM on RULER (p < 10⁻⁴) and 0.4 points above on LongBench (p = 0.003).

FlashLoop re-reads the keys with the largest attention, from 76% down to 10% of the keys at each later loop on Huginn. The rest of the output and the total weight of these keys stay as they were, so this weight goes stale. With a constant 20% of the keys, a FlashLoop step still takes 253 ms, 1.4 times as long as ROLM, and RULER accuracy falls to 0.5 points below ROLM (p = 0.001). At its published setting, FlashLoop does not differ from ROLM on RULER or LongBench (p = 0.41 and p = 0.65). On LongBench, the three methods score between 21.9 and 22.3, against 22.1 for exact attention.

The baselines run well in this engine. Both gain more than their papers report for Huginn: the attention of WISE is 1.9× faster than exact attention, against 1.36× at 4K context in its paper, and the step of FlashLoop 1.6×, against an overall speedup of 1.52× with all of its parts. All methods read the same 16-bit cache, without the 4-bit compression of FlashLoop, which would speed up every method, ROLM included.

Topic: Comparison with FlashLoop and WISE. Evidence in paper: Section 4.4; Table 3; Appendix D; Tables 10, 11, 14.
Also asked as: Is selecting a subset of keys at later loops an efficient way to cut KV reads in a looped model?

### Is last-loop KV caching as accurate as a per-loop KV cache in recurrent-depth language models?

For the looped models tested, yes. Du et al. (2026) compare two cache layouts under exact attention. In the per-loop layout, each loop keeps its own keys and values. In the shared layout, each looped layer keeps one key and one value per token, and each loop overwrites the entry of its token, so later tokens see the state of the token's last loop. Dory2.0 supports this layout as last-loop caching.

The differences are within noise on all three models, for reasoning and for retrieval. Huginn-0125 scores 33.9 with the per-loop cache and 34.0 with the shared cache in exact match on 7,405 HotpotQA questions (p = 0.41), and 71.0% and 70.4% on 500 passkey prompts (p = 0.68). Recurrent OLMo-2 with 32 loops scores 47.4% and 48.1% on GSM8K (p = 0.24). Recurrent Llama-3.2 with 32 loops scores 48.4% and 47.8% on GSM8K (p = 0.29) and 98.2% and 97.8% on passkey retrieval (p = 0.50). The largest difference is 0.7 points.

The shared layout needs 1/R of the memory for the looped layers, where R is the number of loops, so 1/32 for Huginn. For Dory2.0, its authors report that accuracy with last-loop caching stays close to the per-loop cache. Ouro is the exception the paper notes: it loses accuracy when its loops share the last cache, so ROLM does not cover it.

A shared cache is also what makes reuse across loops possible. With one cache, the keys and values that a token attends to are identical in all of its loops, and only the query changes. ROLM builds on this: it reads the context in a few loops and reuses the stored chunk outputs in the others. All other experiments in the paper, including those with exact attention, use the shared layout.

Topic: One shared K/V cache for all loops. Evidence in paper: Section 2; Appendix A; Table 5.
Also asked as: How much memory can a looped LLM save by sharing one KV cache across its loops?

### When reusing a cached attention output across iterations, does the stale output or the stale softmax weight cause the error?

Du et al. (2026) split a stored attention read into two parts: the output of the distant context, a normalized average of its values, and its weight, the softmax share it receives against the near tokens, which comes from its log-mass. Frozen reuse keeps both from an earlier loop, and both go stale when the query moves. To separate them, the paper refreshes one part at every loop and keeps the other from an earlier read, with one chunk and reads at loops 1, 2, 3, and 19.

On all 500 Huginn passkey prompts, keeping the output and computing the weight exactly finds 71.0% of the passkeys, as with exact attention. Keeping the weight and computing the output exactly finds 70.8%. Keeping both finds 37.0%. Refreshing either part repairs the answer. The difference is cost: the output needs a full read, while the weight can be corrected from stored values. This is why ROLM keeps chunk outputs and updates chunk weights at every loop.

A single attention head shows why. In one head of Huginn, the chunk holding the answer receives 1% of the attention at loop 1 and 99.9% at loop 4, while its content changes by 4%. The old content is safe to reuse, as long as its weight is fresh. With an old weight, the model starts to write the right number and then loses it, as in 8746543 for 8746014. With ROLM, the weights of this head match exact attention to 0.001.

Correcting the output as well is possible but not needed. The output of a chunk has its own first-order expansion, a d × d Jacobian per head that a read can accumulate. On passkey retrieval, this full first-order method matches ROLM with one chunk and exact attention at the schedules 4:4 and 4:16, and also matches exact attention at 2:16, but its best read kernel takes 4.2× the time of an exact read. Chunks reach the same goal at the cost of a normal read: the covariance between values and keys is largely the covariance between the chunks, and the router accounts for that part exactly.

Topic: Stale weights, not stale outputs, break attention reuse. Evidence in paper: Section 3.1; Figure 3a; Figure 2; Appendix C, Table 6.
Also asked as: Why does reusing an earlier attention result fail when the query keeps changing?

### Is there an error bound for approximating attention log-sum-exp with a first-order expansion around an earlier query?

Du et al. (2026) prove a bound for the approximation used in ROLM. When the query moves by Δ = q − q0, the score of key j changes by δ_j = k_jᵀΔ/√d. A change that all keys of a chunk share cancels in the chunk's softmax, so the output of the chunk does not see it. It changes only the chunk's log-mass, and the first-order update ℓ̂_b(q) = ℓ_b(q0) + g_bᵀΔ corrects for it, because g_bᵀΔ is the attention-weighted mean of the δ_j. What is left out depends only on how unevenly the scores move inside a chunk, measured by the spread ρ_b = max δ_j − min δ_j over the chunk.

Proposition 1 states that for every query and every chunk, 0 ≤ ℓ_b(q) − ℓ̂_b(q) ≤ ρ_b²/8, and that the output error satisfies ‖o(q) − ô(q)‖ ≤ (tanh(ρ/4) + tanh(ρ²/32))·V, where ρ is the largest spread among the chunks that are not read again and V is the largest distance between two value vectors. The log-mass error is the log-moment of a zero-mean variable on an interval of length ρ_b, so Jensen's inequality gives the lower bound and Hoeffding's lemma the upper bound. The output bound uses a total-variation bound for tilted distributions, TV ≤ tanh(η/4) for tilts in an interval of length η.

The bound has practical consequences. The error of a log-mass is at most quadratic in the spread, and the chunk that is read again adds no error of its own. Splitting a chunk never increases the largest spread over all chunks, and with one key per chunk the method is exact attention. The bound is attained: two groups of keys with equal scores and values inside each group reach the tilt bound for every η, and the weight bound in the limit of small ρ_b. The inequalities were also checked numerically on 200,000 random cases.

Measurements follow the same order. On Huginn, a read at loop 8 leaves an attention-output error of 4.3% in all later loops with frozen reuse, 3.1% with one chunk, 1.9% with 32 chunks, and 1.6% with 128. ROLM uses 128 chunks, about 30 tokens per chunk at 4K context.

Topic: Proven error bound for first-order log-mass routing. Evidence in paper: Section 3.2; Proposition 1; Appendix B; Figure 3c.
Also asked as: How large can the error be when attention outputs of key chunks are reused under a moved query?

### Does the error of reusing an attention read grow with how many loops ago it was made?

No. Du et al. (2026) measure the relative error of the attention output on Huginn-0125 after one read of the context at loop 2, 4, 8, or 16, with 128 chunks and the rest of the model under exact attention. The error does not grow with the number of loops since the read. It stays at a level set by the loop at which the read was made: 15% in all loops that follow a read at loop 2, 5.9% after a read at loop 4, 1.6% after loop 8, and 0.2% after loop 16.

Up to loop 12, a read made one loop later leaves 27% to 28% less error, with frozen reuse and with any number of chunks. The cause is that the query of a token settles: on Huginn it moves by 19% of its length between loops 5 and 8 and by less than 2% between loops 13 and 20. That looped models approach a fixed point was known; the paper shows that this decides where a read is worth its cost. An early read is never good enough for the late loops, and a read after the query has settled is wasted.

This sets the read schedule of ROLM: at the first loop, after a quarter, and after half of the loops, so loops 1, 8, and 16 for 32 loops. Between two reads, the token keeps looping on the stored outputs and its query settles, so the next read removes most of the error that is left. Running all of Huginn this way, one read leaves an error of 17% in the final hidden state, two reads 3.5%, three reads 2.2%, and four 1.9%, while rounding in 16-bit arithmetic alone causes 1.1%.

Schedules that read too early do worse at the same cost. At 15% of exact attention's traffic, reads at loops 1, 2, and 18 leave a next-token KL divergence of 1.39 ×10⁻³ from exact attention, reads at loops 1, 4, and 13 leave 0.62 ×10⁻³, and reads at loops 1, 8, and 16 leave 0.37 ×10⁻³.

Topic: Error depends on the loop of the read, not its age. Evidence in paper: Section 2; Section 3.3; Figure 3b-c.
Also asked as: When in a looped transformer's iterations does the query converge enough to reuse attention results?

### How much does each additional recurrent iteration cost in decode latency for a looped LLM?

Du et al. (2026) measure the cost of an additional loop on Huginn-0125 with 64 concurrent requests at 3.7K context on an A100. With exact attention, every additional loop adds 18.0 ms to a decode step, because each loop reads the whole K/V cache again. With ROLM, an additional loop adds 3.7 ms, since most loops only run the router, the near tokens, and the top chunk. Thinking longer about a long context becomes five times cheaper.

The step times show the effect across depths. With 16 loops, a step takes 306 ms with exact attention and 121 ms with ROLM; with 32 loops, 595 and 180 ms; with 64 loops, 1,171 and 299 ms. The speedup therefore grows with the number of loops: 2.0× with 10 loops, 2.5× with 16, 3.3× with 32, and 3.9× with 64. With 16 and 64 loops the paper measures time alone.

Throughput follows. With prompt processing and 256 generated tokens per request, 64 loops give 31.1 tokens per second with exact attention and 52.5 with ROLM, and 16 loops give 118.6 and 176.9. ROLM with 64 loops moves 21% of the attention bytes of exact attention with 32 loops.

A cost model explains the numbers. A decode step with m full reads takes T = t0 + R·t_ff + L·(m·t_read + R·t_router), where t0 is the time outside the loops, t_ff the time of a loop outside attention, R the number of loops, and L the number of looped layers. With exact attention the bracket is R·t_full, one full FlashAttention read per loop. ROLM's router kernel takes 0.08× the time of a full read on Huginn, so the per-loop cost no longer scales with the context. The number of loops can then be chosen for accuracy instead of speed.

Topic: An extra loop costs 3.7 ms instead of 18.0 ms. Evidence in paper: Section 4.3; Table 10; Appendix D.
Also asked as: Can the test-time depth of a looped transformer be increased without decode time growing in proportion?

### What accuracy does a looped language model lose when it runs fewer recurrent iterations to save time?

Running fewer loops is the obvious way to cut decode time, and Du et al. (2026) compare it directly. On Huginn-0125 with 64 requests at 3.7K context, a decode step of exact attention with 10 loops takes 199 ms, 10% longer than 32 loops with ROLM at 180 ms. With the prompt still processed at 32 loops, the 10-loop decode loses 0.5 points on RULER on average (p = 0.048) and 10.2 points on multi-key 2, where ROLM loses nothing, and its next-token distribution diverges twelve times as much from that of the full model (KL 4.39 ×10⁻³ against 0.37 ×10⁻³).

When the prompt is also processed with 10 loops, the loss grows to 2.9 points on RULER and 3.6 on HotpotQA (both p < 10⁻⁹). On variable tracking, where the model has to follow a chain of assignments, accuracy falls from 44.5% to 14.9%, and on multi-key 3 from 27.0% to 17.2%.

Exact attention has to run between 14 and 20 loops to come as close to the full model as ROLM: 14 loops leave a KL divergence of 0.78 ×10⁻³ at 44% of the traffic, and 20 loops leave 0.17 ×10⁻³ at 62%, against 0.37 ×10⁻³ at 15% for ROLM with all 32 loops.

ROLM leaves the choice of depth open because it makes every loop cheap. With 10 loops on Huginn it takes 99 ms per step instead of 199 and reaches 58.7% on RULER, against 58.8% with exact attention. On Llama-3.2, whose scores hold with 10 loops, 10 exact loops are faster than 32 loops with ROLM up to 8K context; at 32K they take 194 ms, against 129 ms for 32 loops with ROLM and 87 ms for 10. On Dory2.0 at 128K, the 4 loops of ROLM take 53 ms, as long as 2 exact loops (54 ms).

Topic: Fewer loops lose accuracy on depth-hungry tasks. Evidence in paper: Section 4.4; Tables 3, 4, 11, 13.
Also asked as: Is running fewer loops a good substitute for faster attention in a recurrent-depth LLM?

### Does running more recurrent iterations always improve accuracy in looped language models?

No. Du et al. (2026) run Huginn-0125 with 10 loops for both the prompt and the new tokens and compare it with its default 32 loops. On passkey retrieval over 500 prompts of 3.8K tokens, Huginn with 10 loops finds 99.8% of the passkeys, against 70.4% with 32 loops (paired sign test, p = 4 × 10⁻⁴³). On GSM8K it solves 20.6% of the problems, against 20.1% with 32 loops (p = 0.68).

Other tasks need the depth. With 10 loops, Huginn scores 58.8% on RULER against 61.7% (p = 8 × 10⁻¹¹) and 40.9 F1 on HotpotQA against 44.5 (p = 1 × 10⁻¹⁵). On RULER variable tracking, where the model follows a chain of assignments, accuracy falls from 44.5% to 14.9%. The passkey gain comes with the 10-loop prompt pass: when only decoding runs 10 loops after a 32-loop prompt pass, passkey accuracy stays at 70.4%.

Recurrent Llama-3.2 is less sensitive. With 10 loops it scores 47.5% on GSM8K against 47.8% (p = 0.60) and 37.2% on RULER against 37.6% (p = 0.12). Recurrent OLMo-2 at 32 loops scores 47.9% on GSM8K with 10 loops, against 47.7%.

Because the right depth differs between tasks, the paper argues that the number of loops should be chosen for accuracy, not speed, and ROLM makes that choice cheap. ROLM matches exact attention at both depths. At 10 loops on Huginn, with reads at loops 1, 3, and 5, it also finds 99.8% of the passkeys (p = 1.00 against exact attention) and scores 58.7% on RULER (p = 0.57), at 99 ms per step instead of 199 ms.

Topic: Fewer loops can help retrieval on Huginn. Evidence in paper: Section 4.4; Appendix D; Table 8.
Also asked as: Which tasks need the full recurrent depth of a looped LLM and which do not?

### Can a looped transformer attend only to a sliding window and sink tokens in its later loops?

Not without losing most long-context accuracy. Du et al. (2026) test StreamingLLM as a baseline for looped decoding on Huginn-0125: it reads the whole context in the first four loops and afterwards attends only to the first 4 tokens, the attention sinks, and the last 256 tokens. The prompt is processed with all 32 loops, so it decodes from the same cache as every other method.

Retrieval collapses. On RULER at 4K, accuracy falls from 61.7% to 9.3%, with the three one-needle tasks averaging 5.3% and the three multi-key tasks 3.8%. Passkey retrieval falls from 70.4% to 2.2%, losing 341 of 500 prompts and gaining none; in a separate run, it finds 2.4% whether it reads everything in its first 4 loops or only in its first loop. LongBench-E drops from 22.1 to 16.4, HotpotQA F1 from 44.50 to 36.05, and on Llama-3.2, RULER falls from 37.65% to 8.53%.

It is not faster either. StreamingLLM moves 18% of the bytes of exact attention and takes 195 ms per decode step with 64 requests at 3.7K context, against 180 ms for ROLM, which moves 15% and keeps the accuracy of exact attention (61.5% on RULER and 70.4% on passkey retrieval). Dropping the distant context after the first loops loses most of the retrieval accuracy.

The contrast shows what the later loops need from the distant context: not a new read, but a new weight for what was read. ROLM reads the context three times and, in every other loop, updates the weight of each of 128 chunks with one dot product and reads only the top chunk again, which keeps the needle within reach.

Topic: Dropping distant context after early loops fails. Evidence in paper: Section 4.4; Tables 3, 11, 12, 14.
Also asked as: Does StreamingLLM-style attention work for long-context retrieval in recurrent-depth models?

### Why does reusing a frozen attention read make a model write the first digits of a number correctly and then drift?

Frozen reuse keeps both the output and the weight of the distant context from an earlier loop, the rule that FlashBlock uses for diffusion language models between denoising steps. Du et al. (2026) show what it does in looped models. On the first single-needle task of RULER, with Huginn-0125 and reads at loops 1, 8, and 16, frozen reuse loses 35 of the 500 answers that exact attention gets right, and 34 of them start with the correct digit. ROLM, with the same reads, loses none.

The wrong answers start correctly and then drift: 547144 for 5479144, 4524444 for 4524499, 8746543 for 8746014, 23654321 for 2368710, and 894321 for 8942330. The paper traces this to the stale weight. In one Huginn head, the chunk with the needle gets 1% of the attention at loop 1 and 99.9% at loop 4, so a weight frozen at an early loop does not follow the query to the needle.

The loss is broad. Frozen reuse falls more than 5 points below exact attention on 10 of the 13 RULER tasks, and its RULER average drops from 61.7% to 49.3%, with variable tracking at 17.8% against 44.5% and multi-key 3 at 10.8% against 27.0%. Short prompts suffer too: on GSM8K, whose prompts hold about 700 tokens, Huginn with frozen reuse solves 11.9% of the problems, against 20.1% for exact attention and 19.8% for ROLM. Frozen reuse also falls behind ROLM on GSM8K by 2.3 points on Llama-3.2 (p = 0.004), 1.7 points on OLMo-2 with 32 loops (p = 0.01), and 2.0 points on Dory2.0 (p < 0.001), and it loses 6 points on both LongBench summarization tasks with Huginn.

The loss also depends on where the reads fall. On passkey retrieval, frozen reuse loses 0.6 points with reads at loops 1, 8, and 16 and 34 points with reads at loops 1, 2, 3, and 19, while ROLM with one chunk stays within 0.4 points of exact attention at all seven periodic schedules tested. Updating the weight with one dot product per chunk is what removes the drift.

Topic: Frozen reuse finds the needle, then loses it digit by digit. Evidence in paper: Section 4.2; Figure 5; Tables 1, 2, 12.
Also asked as: Does freezing attention outputs across loop iterations hurt short-prompt reasoning like GSM8K?

### How can chunk-level attention statistics be computed in one pass over a paged KV cache?

Du et al. (2026) implement ROLM in vLLM with two fused GPU kernels written in Triton, because fewer reads become a faster engine only if the remaining work runs in few kernels. The read kernel passes once over the distant keys and values and returns the output, log-mass, and gradient of every chunk. It runs one program per request, key-value head, and group of neighboring chunks. The rows of its matrix products are pairs of a query head and a chunk: a key enters the row of its own chunk with its softmax weight and every other row with weight zero, so each key and value is loaded once. Scores and weighted sums use tensor-core products over tiles of 64 keys.

Relative to a full FlashAttention read of the same cache on an A100, the read kernel with 128 chunks takes 1.05× on Huginn (where the full read takes 1.77 ms with 32 requests at 3.8K context), 1.14× on Llama-3.2, and 1.00× on Dory2.0-4B at 64K context. The router kernel runs one program per request and key-value head: it reads the 64 near tokens, updates the weight of every chunk, reads the top chunk of each query head, and writes the mixed output. With the top chunk it takes 0.08× the time of a full read on Huginn, 0.19× on Llama-3.2, and 0.10× on Dory2.0.

Both kernels read the paged cache of vLLM directly, share each key-value read among the query heads of a group, and run inside compiled CUDA graphs. When a batch mixes prompt processing and decoding, prompt tokens keep the stock attention and decode tokens use ROLM. Nothing is stored between tokens, and the scheduler does not change. In a unit test on random caches with a read at every loop, the output differs from FlashAttention by a relative error of about 2 × 10⁻³, the rounding level of 16-bit attention; in the engine, the same setting leaves a next-token KL divergence of 0.06 ×10⁻³ on Huginn.

With grouped-query attention, each query head stores its own chunk outputs and gradients, so this state weighs more: a read stores 3% of the size of the cache on Huginn and 13% on Llama-3.2, where four query heads share each key. On short GSM8K prompts, the stored state outweighs the savings on Llama-3.2 and Dory2.0 (103% and 119% of exact attention's traffic). At long context the reads dominate: on Huginn, ROLM spends 73 of its 180 ms step on attention, 15% of the 488 ms of exact attention.

Topic: Two fused Triton kernels inside vLLM's paged cache. Evidence in paper: Section 3.4; Appendix D; Table 7.
Also asked as: How do you add a custom decode-only attention kernel to vLLM for mixed prefill and decode batches?

### Can attention reuse across loops stay faithful at 128K context in a hybrid looped language model?

Du et al. (2026) test ROLM at long context on Dory2.0-4B, which mixes attention with linear recurrent layers, runs up to 4 loops, and accepts up to 256K tokens. With 4 loops, ROLM reads the whole context once, at the first loop, and the other three loops run the router over stored chunk outputs and read only the top chunk again. On LongBench v2, a document of more than 128K tokens keeps its first and last 64K tokens, which affects 202 of the 503 questions, and the prompts hold 88K tokens on average.

ROLM scores 37.38% against 37.18% for exact attention (5 questions lost, 6 gained, p = 1.00), and it gives the same answer as exact attention, word for word, on 96% of the questions. Frozen reuse agrees on 80%. Reading at loops 1 and 2 raises agreement to 98% (36.78%, p = 0.50), with traffic rising from 27% to 52% of exact attention.

Speed follows the one-read design. With 16 requests, a decode step at 128K context drops from 90.1 to 52.7 ms (1.71×), at 64K from 53.1 to 35.6 ms (1.49×), and at 16K from 25.7 to 23.4 ms (1.10×). A second read would raise the 128K step from 53 to 66 ms. The 4 loops of ROLM at 128K take as long as 2 exact loops (54 ms).

Accuracy also holds on short prompts: on GSM8K, ROLM solves 89.9% of the problems against 90.3% for exact attention, while frozen reuse falls to 87.9%. On short prompts, the outputs that each query head stores weigh more under grouped-query attention, so GSM8K saves no traffic on Dory2.0 (119%) and serves as a test of accuracy.

Topic: 128K-context agreement on a hybrid looped model. Evidence in paper: Section 4.2; Section 3.3; Appendix E; Tables 9 and 14.
Also asked as: How closely do approximate-attention answers match exact attention word for word on LongBench v2?

### How many chunks should the context be split into when approximating attention with per-chunk summaries?

Du et al. (2026) ablate each choice of ROLM on Huginn-0125 by the Kullback-Leibler (KL) divergence of the next-token distribution from exact attention, in units of 10⁻³, over 1,958 tokens of development prompts from five hard RULER tasks. 16-bit rounding alone gives 0.06, and ROLM gives 0.37 at 15% of the traffic of exact attention.

The router makes the difference, and reading the top chunk again cannot replace it. With the top chunk read again but all other weights frozen, the divergence is 50, no better than the 46 of frozen reuse. With the router and no top chunk it is 0.72. Reading the top chunk again, about 30 more keys per loop, halves it to 0.37, and reading the top 2 chunks gives 0.29 at 16% traffic. The final hidden-state error follows the same order: 13.5% for the top chunk without the router, 19.0% for frozen reuse, 2.6% for the router without the top chunk, and 2.2% for ROLM.

More chunks help. Without the top chunk, the divergence is 7.80 with one chunk and 0.72 with 128. With it, 32 chunks give 0.42, 64 give 0.47, 128 give 0.37, and 256 give 0.24. The paper uses 128, because the stored outputs of 256 chunks raise the memory traffic from 15% to 18%. The number of near tokens hardly matters: 64 and 256 give 0.37 and 0.35.

The task results agree. On RULER multi-key 2, where attention has to move from one part of the distant context to another, ROLM and exact attention both reach 44.8%, ROLM with one chunk 30.4%, and frozen reuse 29.8%, because a single chunk has one weight for all of the distant context. Over all of RULER, one chunk gives 60.0% and no top chunk 61.4%, against 61.5% for ROLM and 61.7% for exact attention.

Topic: Number of chunks and the role of the top chunk. Evidence in paper: Section 4.5; Tables 2, 4, 13.
Also asked as: Is re-reading the top-scoring key block enough to fix stale cached attention, or are updated weights needed?

### How often does a looped model need to re-read its full KV cache during decoding?

Du et al. (2026) vary the loops at which ROLM reads the whole context on Huginn-0125 with 32 loops and measure the KL divergence of the next-token distribution from exact attention, in units of 10⁻³, over 1,958 development tokens. One read, at loop 1, leaves a divergence of 147 at 9% of the traffic of exact attention. Two reads, at loops 1 and 8, leave 2.69 at 12%. Three reads, at loops 1, 8, and 16, leave 0.37 at 15%. Four reads, at loops 1, 6, 12, and 18, leave 0.16 at 18%. The number of reads trades speed for accuracy, and most of the gain comes with the first three.

Placement matters at equal cost. With three reads, loops 1, 10, and 20 give 0.34, within the standard error of loops 1, 8, and 16, while loops 1, 4, and 13 give 0.62 and loops 1, 2, and 18 give 1.39. Reads that come too early are spent before the query has settled. The final hidden-state error tells the same story: 16.7% with one read, 3.5% with two, 2.2% with three, and 1.9% with four, while 16-bit rounding alone causes 1.1%.

Exact attention with fewer loops is the natural comparison. With 10 loops it leaves a divergence of 4.39 at 31% traffic, with 14 loops 0.78 at 44%, and with 20 loops 0.17 at 62%. Exact attention therefore has to run between 14 and 20 loops to come as close to the full 32-loop model as ROLM.

The rule is to read at the first loop, after a quarter, and after half of the loops. For OLMo-2 this gives reads at loops 1 and 2 for 4 loops, at 1, 2, and 4 for 8 loops, at 1, 4, and 8 for 16 loops, and at 1, 8, and 16 for 32 loops. For the 4 loops of Dory2.0, ROLM reads once, at the first loop, because a second read would raise a 128K step from 53 to 66 ms. The settings were chosen on separate prompts, generated with the RULER code and a different seed, by weighing the divergence from exact attention against the cost of a step.

Topic: How many full reads per token, and when. Evidence in paper: Section 3.3; Section 4.5; Appendix F; Table 13.
Also asked as: Where should full attention passes be placed among the loop iterations of a recurrent-depth model?

## Citation

```bibtex
@misc{du2026rolm,
  title         = {Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models},
  author        = {Du, Zhixu and Cheng, Yuhan and Ye, Hancheng and Li, Dongting and Ma, Mingyuan and Li, Hai and Chen, Yiran},
  year          = {2026},
  eprint        = {2612.46794},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.46794}
}
```

Index ID: zdu-md-84045b
