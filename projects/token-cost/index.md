# What Does a Token Cost? A Mixture-of-Agents Measurement of Sufficient Per-Token Compute

- Venue: International Conference on Learning Representations (ICLR 2027)
- Year: 2027
- Authors: Zhixu Du, Weijia Han, Hai (Helen) Li, Yiran Chen
- arXiv: https://arxiv.org/abs/2610.02491
- Project page: https://zhixudu.github.io/projects/token-cost/
- Code: https://github.com/ZhixuDu/MoA4TokenVal

## Extended abstract

This paper asks how much computation each generated token requires. Large language models spend the same computation on every token, and speculative decoding, routing, and adaptive-depth methods assume much of it is unnecessary, yet per-token requirements have not been measured. The paper measures them through a token-level Mixture-of-Agents (MoA) lens: fifteen models from Qwen2.5, OLMo-2, and DeepSeek-R1-Distill-Qwen each try to reproduce a checker-verified reference token by token, conditioned on the correct preceding tokens, and the architecture-derived FLOPs of the cheapest agent that succeeds define the token's sufficient compute, which upper-bounds what the token requires. Casting token-level MoA as a Markov decision process, the paper shows that the minimum-cost selector for a fixed reference picks the cheapest matching agent at each position, so the summed map is the minimum reproduction cost and bounds the cost of any correct response.

On GSM8K, MATH-500, and HumanEval, a 0.5B agent reproduces 92-95% of reference tokens, and across the Qwen, OLMo, and R1-distilled panels the most expensive 10% of tokens account for 64-80% of estimated FLOPs. Allocation remains uneven when unresolved tokens are excluded rather than priced at twice the largest model's cost, with resolved-only Gini coefficients from 0.218 to 0.547. Families also share an ordering of expensive positions: after controlling for surprisal and position, partial Spearman correlations among Qwen2.5, OLMo-2, and Falcon3 range from 0.322 to 0.398 on Qwen-written and 0.417 to 0.475 on Llama-written references. The association is positive on all twelve benchmarks (50,019 prompts across math, code, question answering, knowledge, and commonsense), moves by less than 0.05 under alternative success criteria, a second verified response, memorization screening, and GSM-Symbolic, reaches 0.520 on text from a Qwen3-30B-A3B mixture-of-experts generator, and exceeds greedy or soft speculative-rejection signals (0.15-0.38). Digits, operators, word length, frequency, and position explain only 2.5-3.2% of ranked variance, and reproduction indices correlate 0.209 to 0.213 with FlexiDepth's learned layer allocations.

Cheap reproduction does not ensure reliable continuation. When a 0.5B model generates from a verified midpoint before Qwen-72B resumes, the accuracy gap grows from -0.09 points at one token to -9.44 points at 64 tokens, against -1.50 points for a 7B model. Completing the whole suffix costs the 0.5B model 54.08 points from the prompt and 37.64 from the midpoint, and reference cost weakly predicts handover loss (Spearman 0.195).

On all 500 MATH-500 problems, the oracle map of 0.5B agreement with a 72B reference helps routing reach 69.6% accuracy at a projected 5.12 seconds, compared with 68.4% and 7.59 seconds for the best confidence-routing baseline. Setting draft lengths from runs of matching positions uses 32.6% fewer draft tokens than a fixed 16-token window with similar accepted tokens, and about 20% lower projected latency (3.99 versus 4.98 seconds) at similar accuracy; the reduction ranges from 8.3% to 24.7% across 36 timing scenarios. Latencies are projected from published Qwen2.5 vLLM benchmarks, and a logical FLOP ledger shows drafting spending more FLOPs than the 72B model alone. These comparisons reveal remaining allocation headroom, motivating controllers that exploit sufficient-compute structure without advance reference access.


## Original abstract (arXiv)

Large language models spend the same amount of computation on every token they generate, regardless of how difficult each token is to produce. Methods such as speculative decoding and model routing are built on the premise that much of this computation is unnecessary, yet the computation an individual token actually requires has not been measured. We measure it through a Mixture-of-Agents (MoA) lens: a panel of fifteen language models of increasing capacity, drawn from three families, in which every agent attempts to reproduce a reference sequence token by token, conditioned on the correct preceding tokens. We define the inference cost of the smallest agent that succeeds as the token's sufficient compute, which upper-bounds what the token requires. On three core benchmarks, a 0.5B agent reproduces 92–95% of reference tokens. Across Qwen, OLMo, and R1-distilled panels, the most expensive 10% account for 64–80% of estimated FLOPs. On all 500 MATH-500 problems, the MoA-derived map helps model routing reduce projected latency from 7.59 to 5.12 seconds while slightly improving accuracy, relative to the best confidence-routing baseline. The MoA-map helps drafting use 32.6% fewer draft tokens and approximately 20% lower projected latency than fixed-window drafting at similar accuracy. These comparisons reveal remaining allocation headroom, motivating controllers that exploit sufficient-compute structure.

## Questions this paper answers

### How much computation does each individual token in an LLM response actually need?

One measurable answer is the computation of the smallest model that, given the prompt and the correct preceding tokens, predicts that token. Du et al. (2026) call this a token's sufficient compute and measure it with a panel of fifteen models from the Qwen2.5, OLMo-2 and DeepSeek-R1-Distill-Qwen families. Because the successful model is an observed witness, the value is an upper bound on what the token requires: adding more agents to the panel can only tighten it.

Formally (Definition 1), take a reference response accepted by a binary task checker. At each position the reference state is the prompt plus all preceding reference tokens. A model succeeds if its greedy prediction equals the reference token; top-five and p of at least 0.5 criteria are reported as alternatives. The token's sufficient compute is the minimum cost among successful models, and a position where no model succeeds is called unresolved. Cost is architecture-derived FLOPs for one next-token prediction, counting attention and feed-forward matrix multiplications, router and vocabulary projections, with an attention term that grows with the cached prefix. Scoring uses teacher forcing, and every model is evaluated at every position.

Measured this way, most tokens are cheap. Within the Qwen2.5 panel, the 0.5B model reproduces 91.86-95.24% of Qwen2.5-72B reference tokens on GSM8K, MATH-500 and HumanEval. The remaining tokens are few but expensive: the most expensive 10% account for 63.66-79.54% of estimated FLOPs in the Qwen panel and 64-80% across all three panels. Different families also agree on which positions are expensive after controlling for surprisal and position.

Two qualifications matter. The map depends on the chosen reference, and another correct response may have a different cost profile; exact matching also excludes alternative valid wordings. And cheap reproduction under the correct prefix does not ensure that a small model can continue on its own.

Topic: Measuring per-token compute requirements of LLMs. Evidence in paper: Section 2, Definition 1.
Also asked as: Is there a way to measure which generated tokens could have been produced by a much smaller model?

### How can choosing among several LLMs at each decoding step be formulated as an MDP?

Treat each language model as a policy and the choice of model as an action taken by a controller at every decoding step. Du et al. (2026) formulate token-level mixture-of-agents this way. The state is the prompt plus the tokens generated so far, the next token is appended deterministically, generation ends at an end-of-sequence token or a length cap, and the terminal reward is a task checker's verdict. A controller selects agent k with probability sigma(k | s) and then samples from that agent, so the effective next-token policy is the mixture of agent policies weighted by sigma (Eq. 3).

The controller's objective is to maximise the expected checker reward subject to an expected compute budget on the summed per-token FLOPs of the selected agents (Eq. 4). The formulation is idealised: each agent's prefix cache is assumed available and switching agents costs nothing. An agent choice matters twice, through its immediate cost and through the continuation, because different agents can emit different tokens and lead to different states.

When the target response is fixed in advance, the problem simplifies. The admissible agents at each position are those whose greedy prediction equals the reference token, and all of them emit the same token and reach the same next state, so the remaining cost is shared. The Bellman recursion becomes J_t = d_F(t) + J_{t+1} with J_{T+1} = 0 (Eq. 7), and the minimum-cost controller picks the cheapest matching agent at each position (Eq. 8). The total equals the sum of per-token sufficient compute (Eq. 9). Algorithm 1 computes this with teacher forcing and marks positions with no matching agent as unresolved.

The simplification does not hold off the reference. The paper's handover experiments show that letting a 0.5B model generate on its own moves accuracy relative to Qwen2.5-72B from -0.09 points at one token to -9.44 points at 64 tokens. Related formulations include COLLAB, which selects off-the-shelf policies in a shared decoding MDP by long-term utility, and CITER, which casts small/large token routing as an MDP.

Topic: Token-level mixture-of-agents as decision process. Evidence in paper: Section 3, Eqs. 3-9, Algorithm 1, Figure 2.
Also asked as: What is the optimal per-token model selector when the target output is known in advance?

### Does the cost of reproducing one correct answer bound the cost of producing any correct answer?

Under stated assumptions, it bounds that cost from above. Du et al. (2026) prove in Appendix B.2 that the summed per-token sufficient compute along a checker-passing reference equals the minimum cost over all selectors that reproduce that reference exactly (Eq. 15). The task-correct objective allows those selectors and also any that produce a different correct response, so its optimum is at most the same sum: the cost of producing some correct answer is at most the cost of reproducing the measured one.

The assumptions are explicit. All panel models share a token alphabet, decode greedily with a fixed deterministic tie-breaking rule, and have additive, positive next-token FLOP costs; prefix caches are available; there is no switching or state-construction overhead; every reference token is resolved; and the selector may know the full reference and all panel predictions in advance. The proof is short. Choosing a cheapest matching model at position one keeps the generated prefix equal to the reference, and induction carries this forward. Conversely, any selector that reproduces the reference must choose a matching model at every position and so pays at least the per-token minimum there. If stopping is to be reproduced, the stop token must be covered too.

A separate local witness bound handles larger model classes. For a candidate class containing the tested family, the cheapest member whose deterministic prediction equals the token at that prefix costs at most the measured value whenever a tested member succeeds. This is why the measurement is described as an observed upper bound that more agents can only tighten.

The result does not give a lower bound, and another correct response may have a different cost profile. The empirical corpus also departs from the idealisation: unresolved tokens occur at rates of 0.14-8.72% across panels and references, families use different tokenizers, and the cost proxy omits map acquisition and model-state transfer.

Topic: Upper-bound semantics of reference reproduction cost. Evidence in paper: Appendix B.2.
Also asked as: What assumptions make greedy per-token model selection cost-optimal?

### What fraction of a large model's output tokens can a 0.5B model predict correctly under teacher forcing?

Most of them. Du et al. (2026) find that Qwen2.5-0.5B-Instruct, given the prompt and the correct preceding tokens, reproduces 91.86-95.24% of the tokens in verified Qwen2.5-72B-Instruct responses on GSM8K, MATH-500 and HumanEval (shown as 91.9%, 94.2% and 95.2% in Figure 1). The smallest members of other families behave similarly on the same references: OLMo-2 1B reproduces 89.34-91.74% and DeepSeek-R1-Distill-Qwen 1.5B reproduces 89.80-92.27%.

The measurement is teacher-forced. Each model receives the prompt rendered with its own chat template, the reference answer is appended, and vLLM returns log probabilities for every answer position. A token counts as reproduced if it is the model's top-ranked prediction. Each model always receives the reference prefix, even where its own previous prediction disagreed, and every model is evaluated at every position. The same 1,800 Qwen-written references (1,281 GSM8K, 375 MATH-500 and 144 HumanEval) are scored by all three panels in their native tokenizations.

The remaining tokens carry much of the compute. In the Qwen panel the most expensive 10% of tokens account for 63.66-79.54% of estimated FLOPs, and positions that no panel model reproduces are rare: 0.76%, 0.49% and 0.14% for the three datasets.

High agreement under the correct prefix does not mean the small model can generate unassisted. When the 0.5B model generates 64 tokens from the verified midpoint before Qwen2.5-72B resumes, accuracy falls by 9.44 points relative to an uninterrupted 72B continuation, and completing the whole response from the prompt costs 54.08 points. Exact matching also ignores alternative wordings that would be equally valid.

Topic: Small models reproduce most reference tokens. Evidence in paper: Section 4.1, Figures 1 and 3.
Also asked as: How often do small and large LLMs agree on the next token in math and code responses?

### Is the compute needed for LLM generation concentrated in a few hard tokens?

By the sufficient-compute measure, yes. Du et al. (2026) assign each reference token the FLOPs of the cheapest panel model that reproduces it and find that the most expensive 10% of tokens account for 63.66-79.54% of estimated FLOPs in the Qwen2.5 panel, 63.75-69.37% in OLMo-2 and 67.19-74.76% in DeepSeek-R1-Distill-Qwen, across GSM8K, MATH-500 and HumanEval. The top 1% of tokens account for 52.94-60.14%, 16.25-19.87% and 11.47-15.02% respectively.

The concentration follows from the reproduction pattern. Most tokens are reproduced by the smallest model, for example 91.86-95.24% by Qwen2.5-0.5B, while a small set needs a much larger model or none in the panel. Tokens are ordered by cost, and the top-p share divides their cumulative cost by the total over all reference tokens. Per dataset in the Qwen panel, the top 1% and top 10% shares are 56.86% and 79.54% on GSM8K, 60.14% and 71.98% on MATH-500, and 52.94% and 63.66% on HumanEval. Qwen shows sharper concentration in the top percentile, consistent with its wider range from 0.5B to 72B.

These all-token shares price each unresolved token at twice the FLOPs of the panel's largest model, an assumption made for the plots. Excluding unresolved tokens lowers the shares but leaves allocation uneven: the top 10% of resolved tokens hold 51-60% for Qwen2.5, 40-44% for OLMo-2 and 26-32% for R1-Distill-Qwen, with resolved-only Gini coefficients from 0.218 to 0.547.

The expensive tail is not easy to spot from the surface: digit and operator indicators, word length, frequency and position explain only 2.5-3.2% of the variance in ranked reproduction demand. Different model families do, however, partly agree on which positions are expensive.

Topic: Heavy-tailed concentration of per-token compute. Evidence in paper: Section 4.1, Figure 3, Table A6.
Also asked as: What share of FLOPs do the hardest 10% of tokens require?

### How sensitive are token compute concentration measurements to tokens no model in the panel can reproduce?

The concentration result weakens but holds when unresolved tokens are dropped. Du et al. (2026) report that under the plotted convention, which prices each unresolved token at twice the FLOPs of the panel's largest model, the top 10% of tokens hold 63.66-79.54% of estimated FLOPs in the Qwen panel. Among resolved tokens only, the top 10% hold 51-60% for Qwen2.5, 40-44% for OLMo-2 and 26-32% for DeepSeek-R1-Distill-Qwen, and Gini coefficients of resolved costs range from 0.218 to 0.547.

The convention matters because an unresolved position has no observed successful agent and so no finite sufficient compute under the paper's definition. The factor of two is an assumption for visualisation; it does not say what an untested model would cost or that the token truly needs a larger model. Unresolved rates on Qwen-written references are 0.76%, 0.49% and 0.14% for the Qwen panel on GSM8K, MATH-500 and HumanEval; 2.80%, 2.99% and 2.08% for OLMo-2; and 5.73%, 4.77% and 3.59% for R1-Distill-Qwen. On Llama-written references the OLMo panel reaches 8.72% on MATH-500.

The resolved-only Gini coefficients (Table A5) use measured costs without imputation. On Qwen-written text they are 0.547, 0.451 and 0.514 for the Qwen panel and 0.330, 0.365 and 0.316 for OLMo-2. On Llama-written text they are 0.543, 0.547 and 0.243 for Qwen and 0.385, 0.467 and 0.218 for OLMo-2, in the order GSM8K, MATH-500, HumanEval. Pooled over the Qwen panel's resolved tokens, 3.03% of tokens carry half the assigned FLOPs.

The two conventions summarise different populations, since the resolved-only calculation uses resolved tokens for both the percentile and the total. Allocation is uneven under both.

Topic: Cost conventions for unresolved tokens and Gini. Evidence in paper: Appendix C.1, Tables A5, A6.
Also asked as: What Gini coefficient describes the inequality of per-token compute in LLM outputs?

### Do different LLM families find the same tokens hard to predict?

To a measurable degree, yes. Du et al. (2026) find that the Qwen2.5, OLMo-2 and Falcon3 families agree on which word positions need larger models. After controlling for generator surprisal, probe surprisal and position, pairwise partial Spearman correlations pooled over GSM8K, MATH-500 and HumanEval range from 0.322 to 0.398 on Qwen-written references and from 0.417 to 0.475 on Llama-written references.

Each token gets a reproduction index, the smallest model in a family's size ladder that reproduces it under teacher forcing. Because families use different tokenizers, predictions are aligned to common words, each word takes the largest index among its tokens, and unresolved words get an index above the panel. The partial correlation removes the ranks of generator surprisal, probe surprisal (from Llama-3.1-8B-Instruct) and log position before correlating. Core Qwen text contributes 319,336 words from 1,800 items and Llama text 302,959 words from 1,797 items, with 2,000 item-bootstrap resamples.

Pairwise, Qwen2.5/OLMo-2 gives 0.322 and 0.417 on Qwen and Llama text, Qwen2.5/Falcon3 0.380 and 0.475, and OLMo-2/Falcon3 0.398 and 0.447. The reasoning-distilled R1-Distill-Qwen panel correlates 0.255/0.379 with Qwen and 0.267/0.369 with OLMo. The association is positive on all twelve benchmarks, changes by less than 0.05 under additional controls and alternative criteria, reaches 0.520 on text from a Qwen3-30B-A3B mixture-of-experts generator, and is stronger than greedy or soft speculative-rejection signals on the same text.

The paper limits the claim. The comparisons do not separately control architecture, tokenization, training data or instruction tuning, R1-Distill-Qwen shares Qwen lineage, and independent families may share training data. The results establish a shared ordering within the evaluated panels, without identifying its source or showing that a map transfers between families.

Topic: Shared token difficulty ordering across model families. Evidence in paper: Section 4.1, Table 1, Figure 6.
Also asked as: Is per-token difficulty in generated text consistent across model families beyond surprisal?

### Is cross-model agreement on hard tokens explained by memorization or benchmark contamination?

The checks in Du et al. (2026) suggest memorization does not drive it, though they cannot rule out training overlap. A screening campaign tested answer recall without demonstrated solution ability and continuation of problem text across six model sizes (Qwen 0.5B, 1.5B, 7B and 72B, OLMo 7B and 32B). It flagged 33 of the 1,758 intersection items. Removing them left the Qwen/OLMo partial correlations at 0.321 and 0.416 on Qwen- and Llama-written text, against 0.322 and 0.417 originally. On 5,000 transformed GSM-Symbolic prompts the correlations were 0.319 and 0.384.

Other controls move the estimate by less than 0.05. Adding word length and token counts gives 0.321/0.416; adding frequency and approximate entropy 0.299/0.406; adding both families' loss gaps 0.276/0.409; adding smallest-model surprisals 0.322/0.409. Restricting to high-confidence reference words gives 0.287/0.400. Changing the success criterion to top-five gives 0.302/0.443 and to p of at least 0.5 gives 0.355/0.451. Scoring a second verified response per problem gives 0.328/0.409.

The association is positive on all twelve benchmarks. On Qwen-written text, per-dataset values range from 0.286 on MBPP+ to 0.440 on HumanEval, and on Llama-written text NQ-Open reaches 0.555. Splitting MATH-500 by difficulty gives 0.315/0.460 for levels 1 to 3 and 0.337/0.464 for levels 4 and 5. On text from the Qwen3-30B-A3B mixture-of-experts generator the pooled correlation is 0.520 across 293,082 words.

The paper states that screening does not certify that unflagged items were absent from training, that GSM-Symbolic's public release does not establish absence either, and that independently developed families may share training data.

Topic: Robustness checks on cross-family agreement. Evidence in paper: Appendix C.2, Tables A3, A4.
Also asked as: Does shared token difficulty hold across math, code, QA, and commonsense benchmarks?

### Is small-versus-large model disagreement a good proxy for token difficulty across families?

It is a weaker cross-family signal than the full reproduction ordering. Du et al. (2026) compared each family's smallest and largest models (for Qwen and for OLMo) using greedy disagreement and a soft overlap computed from cached truncated probabilities, which are proxies for speculative-decoding rejection. Under the same controls for surprisal and position, the cross-family partial correlations were 0.150 and 0.199 for greedy rejection and 0.179 and 0.384 for soft rejection, on Qwen- and Llama-written text, against 0.322 and 0.417 for the reproduction indices.

The two signals measure different things. A small-versus-large disagreement is a single binary contrast between two models. The reproduction index uses the whole size ladder, recording the smallest model, such as 0.5B, 1.5B, 3B and so on up to 72B in the Qwen panel, that reproduces the token given the correct prefix, with unresolved tokens placed above the panel. The paper reports that positions marked as hard by this graded ordering are more consistent across families than positions where the extreme pair disagrees. The soft overlap omits probability mass outside the stored top entries, so it approximates rather than equals an exact full-vocabulary acceptance probability.

Controlling for the loss gaps directly does not remove the shared ordering: adding both families' smallest-to-largest loss gaps as controls moves the reproduction correlations from 0.322 to 0.276 and from 0.417 to 0.409.

For speculative decoding, the paper uses the reproduction map of the 0.5B model against a 72B reference as an oracle to set draft lengths, which proposes 32.6% fewer draft tokens than a fixed 16-token window with similar accepted tokens. Prior work cited in the paper also notes that a rejected proposal can still be a valid continuation.

Topic: Reproduction difficulty versus speculative acceptance signals. Evidence in paper: Section 4.1, Appendix C.2.
Also asked as: How consistent are speculative decoding rejection positions across different model families?

### Can token type, such as numbers or punctuation, predict which tokens need a larger model?

Only weakly. Du et al. (2026) find that longer words have a weak positive association with reproduction demand, while digit-containing spans and operator or punctuation spans have weak negative associations, meaning they tend slightly toward cheaper positions. Regressions of ranked reproduction demand on digit and operator indicators, word length, frequency and position have R-squared values of 0.025 and 0.032 on Qwen- and Llama-written text, so these surface features explain only 2.5-3.2% of the variance.

Reproduction demand here is a word-level index: the smallest model in a size ladder that reproduces each token of the word given the correct prefix, with unresolved words placed above the panel. Frequency is estimated from the available text. The regressions measure the linear explanatory power of this particular feature set.

The same features also fail to explain why different model families agree on which positions are hard. Adding word length and token counts to the controls leaves the Qwen/OLMo partial correlation essentially unchanged (0.321 and 0.416 versus 0.322 and 0.417), and adding frequency and approximate entropy lowers it only to 0.299 and 0.406.

This matters because the expensive positions carry much of the compute: the most expensive 10% of tokens account for 63.66-79.54% of estimated FLOPs in the Qwen panel. The paper concludes that simple surface categories give limited guidance about which tokens need larger models, and lists identifying the contextual and semantic properties of this expensive tail as an open direction.

Topic: Surface features poorly predict expensive tokens. Evidence in paper: Section 6, Appendix C.2.
Also asked as: Which lexical features explain per-token compute demand in LLM reasoning text?

### If a small model agrees with a large model token by token, can it safely generate several tokens on its own?

Not reliably beyond a few tokens. Du et al. (2026) let a smaller Qwen2.5 model generate up to L tokens from the verified reference midpoint and then hand the combined text back to Qwen2.5-72B. Relative to an uninterrupted 72B continuation, the 0.5B model's accuracy difference was -0.09 points at one token, -0.86 at 8, -2.19 at 16, -4.53 at 32 and -9.44 at 64. Larger models degrade less: at 64 tokens the losses are 4.68 points for 1.5B and 1.50 points for 7B.

The reason is the difference between teacher forcing and generation. The sufficient-compute map measures whether a model reproduces a token when given the correct prefix. Once a small model's prediction is used, it changes the prefix that later predictions condition on, so the effect includes deviations, alternative solution paths and recovery. Scheduled sampling and exposure-bias research address the same distinction.

The reference map is a weak guide to who can safely take over. Across 1,758 items, the fraction of suffix words assigned to the 14B rung or higher has a Spearman correlation of only 0.195 with the 0.5B model's midpoint accuracy loss. The paper therefore argues for choosing model capacity and delegation length jointly.

Protocol: the 1,758 core problems with verified references from both generators; both arms start from the same Qwen-written prefix and receive no further reference tokens; 16 completions per condition, paired by problem; 590,688 small-model completion conditions in total. Memorization screening barely changes the results, moving the pooled 0.5B handover difference at a quarter of the reference from -0.504 to -0.500.

Topic: Teacher-forced agreement versus free-running continuation. Evidence in paper: Section 4.2, Figure 4a, Table A8, Appendix D.
Also asked as: How quickly does accuracy degrade when a small LLM takes over generation for a few tokens?

### How much accuracy does a small model lose when it finishes a reasoning chain started by a large model?

It depends strongly on the small model's capacity and on how late the handover happens. Du et al. (2026) let Qwen2.5 models from 0.5B to 32B complete a verified Qwen2.5-72B prefix starting at character fractions 0, 0.25, 0.5, 0.75 and 0.9 of the reference. Pooled across GSM8K, MATH-500 and HumanEval, the 0.5B model loses 54.08 accuracy points relative to a 72B continuation when generating from the prompt and 37.64 points when starting from the midpoint. The 32B model stays near zero.

Per dataset (Table A9), on GSM8K the 0.5B model's loss shrinks from 52.88 points at the prompt to 35.08 at the midpoint and 10.62 at 0.9, while 7B loses 4.51 at the prompt and 0.72 at 0.9. On MATH-500, 0.5B loses 55.76, 45.59 and 16.35 at those points, and 32B ranges from +1.17 at the prompt to +0.02 at 0.9. On HumanEval, 0.5B loses 60.98 from the prompt and 18.56 at 0.9, and 32B loses 2.80 from the prompt.

Both orderings are regular. Across 35,156 paired item, size and start cells, the pooled size ordering has zero inversions among 15 adjacent comparisons, and the start-position ordering has two inversions among 16. Handing over later reduces the cost of switching to a smaller model, and larger models reduce it further.

Bounded delegation is far cheaper than full completion: in a separate sweep, a 7B model loses 1.50 points after 64 delegated tokens before 72B resumes. The paper relates these experiments to Reasoning Relay, LLM Shepherding and RelayGen, and frames them as characterising the gap between conditional reproduction and sustained continuation rather than introducing model switching.

Topic: Mid-solution handover by capacity and start point. Evidence in paper: Section 4.2, Figure 4, Tables A8, A9.
Also asked as: Does handing over later in a solution reduce the accuracy cost of switching to a smaller model?

### How much headroom is left in confidence-based small/large token routing?

On MATH-500 there is measurable headroom. Du et al. (2026) gave a routing controller oracle access to the positions where Qwen2.5-0.5B matches a greedy Qwen2.5-72B reference. With that information, routing reached 69.60% accuracy at a projected 5.12 seconds per response. The best confidence-threshold cascade (threshold 0.99) reached 68.40% at 7.59 seconds, and 72B alone reached 69.20% at 19.03 seconds. Because the map requires advance access to the reference, this is an upper-envelope estimate of what better allocation information could unlock, not a deployable router.

The confidence baseline follows the TokenCascade Chow rule: use the 0.5B model when its maximum next-token probability is at least a threshold, otherwise ask the 72B model. Across thresholds of 0.5, 0.8, 0.95 and 0.99, it reached 40.00%, 60.00%, 66.60% and 68.40% accuracy at 2.80, 4.45, 5.91 and 7.59 seconds. The map-guided policy selects 0.5B at mapped positions, checks that the small model's actual token equals the stored reference token, and otherwise defers to 72B; once the generated prefix departs from the reference it uses 72B. All routing policies share a scheduler that collects deferred target requests after at most 16 small-model steps.

Paired against the 0.99 threshold on the same 500 problems, the map policy differs by +1.20 points of accuracy and -2.46 seconds of projected time. Map fallback occurred on 100 routing responses, and all departures stay in the totals. Logical compute was 96.71 TFLOPs versus 100.38 for the 0.99 cascade.

Projected times come from a model fitted to published vLLM benchmarks and exclude map acquisition. The paper names building controllers that recover this headroom without exhaustive model evaluation or advance reference access as an open problem.

Topic: Oracle token routing versus confidence cascades. Evidence in paper: Section 4.3, Figure 5a, Tables A10, A11.
Also asked as: What would an oracle router that knows token agreement achieve on MATH-500?

### How much speedup is left if speculative decoding knew the ideal draft length per block?

Du et al. (2026) estimate roughly 20% projected latency headroom on MATH-500 relative to a fixed 16-token draft window. Their map drafting sets each draft block to the upcoming run of positions where Qwen2.5-0.5B matches a Qwen2.5-72B reference, capped at 16 tokens. Projected latency was 3.99 seconds per response, against 4.98 for the fixed window and 4.69 for confidence-adaptive drafting, a reduction of up to 19.9%, with accuracy of 69.40% versus 69.00% for both baselines. The map is supplied as an oracle, so this measures available headroom rather than a deployable method.

The saving comes from avoided rejections. Map drafting proposed 301,691 draft tokens across the dataset versus 447,731 for the fixed window, 32.6% fewer, while accepted draft tokens were similar (268,577 versus 269,286) and mean target calls were similar too (57.62 versus 56.87 per response). Fixed-window drafting spends much of its draft work on tokens the target then discards. The adaptive baseline stops a block when a proposed token's probability falls below 0.4.

Across 36 timing scenarios that rescale the per-position cost, the small-model speed and the verification overhead, map drafting stayed faster than fixed-window and adaptive drafting by 8.3-24.7% and 7.3-18.4%. The logical FLOP ledger moves the other way: map drafting used 112.07 TFLOPs, fixed drafting 154.30 and adaptive 140.52, all above 72B alone at 101.92, because rejected drafts and verification add arithmetic even as they shorten sequential time.

Map fallback occurred on 169 speculative responses. The paper reads small accuracy differences as outcomes of this backend, not as evidence that draft length changes an exactly preserved target policy.

Topic: Choosing speculative draft length from agreement maps. Evidence in paper: Section 4.3, Figure 5b, Appendix E.1, Table A10.
Also asked as: Do fixed-window drafts waste many rejected tokens compared with an oracle draft length?

### How do you count per-token inference FLOPs for a transformer with a KV cache?

Count matrix-multiplication FLOPs from the released model configuration, with one multiply-add counted as two operations, and add an attention term that grows with the cached prefix. Du et al. (2026) write the cost of one next-token prediction with p cached prefix tokens as c(s) = A + B p + H (Eq. 13). With hidden width h, query width q, key/value width r, L layers and vocabulary V, A sums 4h(q + r) for the query, key, value and output projections, 6h times the active feed-forward width for the gate, up and down matrices, and 2h times the number of routed experts for MoE routers. B = 4Lq covers the two attention matrix products per query-key pair, and H = 2hV is the vocabulary projection.

For sparse layers only the selected experts count; Qwen3-30B-A3B uses eight active experts out of 128 per layer. Embedding lookup, normalisation, activations, bias additions, rotary embeddings, softmax and expert dispatch are excluded, as are kernel padding, communication and memory movement. A whole request with m input and n generated tokens (Eq. 14) costs m A plus B m(m+1)/2 attention pairs for prefill, one vocabulary projection, and n-1 cached decoding steps at prefix lengths m+1 through m+n-1.

The paper's ledger shows why speculative decoding can lower latency while raising total FLOPs. On MATH-500, 72B alone used 101.92 TFLOPs at a projected 19.03 seconds, while fixed 16-token drafting used 154.30 TFLOPs at 4.98 seconds, adaptive drafting 140.52 at 4.69, and map-guided drafting 112.07 at 3.99. The ledger includes prompt prefill, cache catch-up, rejected drafts and target verification. Verifying n positions in one target call costs far less time than n sequential calls, so extra arithmetic can still shorten wall-clock time; logical FLOPs do not capture memory traffic.

Topic: Architecture-derived FLOP accounting for decoding. Evidence in paper: Appendix B.1, Eqs. 12-14, Table A10.
Also asked as: Why can speculative decoding lower latency while increasing total FLOPs?

### How can one project LLM decoding latency from published tokens-per-second benchmarks?

Fit a two-parameter cost model per model to published whole-request timings, then apply it to the forward calls and positions a policy actually used. Du et al. (2026) project time as the sum over the small and target models of a_m K_m + b_m (F_m - K_m) (Eq. 18), where K_m is the number of forward calls and F_m the total input positions processed, including prompt tokens, cache catch-up and rejected speculative tokens. A single-position call costs a_m, and processing n positions together costs a_m + b_m(n-1), so parallel verification is not priced as n sequential calls.

The anchors are the official Qwen2.5 BF16 benchmarks for vLLM 0.6.3 on A100 80GB GPUs, with four GPUs for the 72B target and one for the 0.5B model. a_m is the inverse of the shortest-input generation rate, 31.37 and 311.55 output tokens per second for 2,048-token outputs. b_m is fitted by least squares to published total times at input lengths 6144, 14336 and 30720 (Eq. 19). The fit gives 3.210 and 0.03683 ms for 0.5B and 31.878 and 0.28557 ms for 72B, and reproduces the published times with a maximum relative error of 2.13%.

Sensitivity is checked by scaling the per-position coefficients by 0, 0.5, 1 and 2, small-model times by 0.5, 1 and 2, and adding 0, 0.5 or 1 target-call equivalents per verification. Across all 36 combinations, map-guided drafting stayed faster than fixed-window and adaptive drafting by 8.3-24.7% and 7.3-18.4%. These ranges describe chosen assumptions, not statistical intervals.

The projection assumes a warm, single-request scenario with both models resident and running sequentially. It omits kernel differences, nonlinearities, switching and controller overhead, queueing, loading, network delivery and map acquisition, so the numbers are conditional model-execution estimates, not measured end-to-end latencies.

Topic: Latency projection from published throughput benchmarks. Evidence in paper: Appendix E.2, Eqs. 18-19.
Also asked as: How sensitive are speculative decoding speedup estimates to timing assumptions?

### Do layer-skipping models spend more depth on the tokens that need larger models?

There is a weak positive association overall. Du et al. (2026) compared FlexiDepth's learned layer allocations with their reproduction indices, which record the smallest model in a family's size ladder that reproduces each token given the correct prefix. On 600 released generations, the pooled partial rank correlations were 0.209 using the Qwen panel and 0.213 using the OLMo panel.

The data are the released FlexiPatterns records: 600 generations and 82,783 labelled native tokens from FlexiDepth, a learned layer-skipping policy within Llama-3-8B. Allocations and panel indices are aligned to words, the first word of each response is dropped because it includes prefill effects, each task split's mean is subtracted, and the partial rank correlation controls for log position and word length.

The association varies widely by task (Table A7, 100 responses per split). Copy shows almost none, 0.061 and 0.062 over 24,770 words, and repeat is low at 0.130 and 0.120. Continue (0.277 and 0.267), summarize (0.283 and 0.294) and add (0.289 and 0.291) are moderate, and product is highest at 0.405 and 0.389. On the 68 verified addition outputs, the Qwen-panel correlation is 0.273. The multiplication split compares allocations on incorrect generations, with no verified subset.

The two quantities measure different things: the reproduction index asks which complete model can reproduce a token, while learned depth is an internal allocation within one model. The paper places this comparison alongside other within-model allocation methods such as CALM and Mixture-of-Depths.

Topic: Agreement with learned layer-skipping allocations. Evidence in paper: Appendix C.3, Table A7.
Also asked as: How does learned adaptive depth relate to cross-model token difficulty?

### Is there a study scoring many model sizes against verified responses on math, code, and QA benchmarks?

Du et al. (2026) build checker-verified references from Qwen2.5-72B-Instruct and Llama-3.3-70B-Instruct on twelve benchmarks totalling 50,019 prompts, and score them token by token under teacher forcing with several model ladders: Qwen2.5 from 0.5B to 72B (seven sizes), OLMo-2 (1B, 7B, 13B, 32B), DeepSeek-R1-Distill-Qwen (1.5B, 7B, 14B, 32B) and Falcon3 (1B, 3B, 7B, 10B).

The benchmarks and checkers are GSM8K (1,319 prompts, numeric answer with tolerance), MATH-500 (500, symbolic equivalence via Math-Verify), HumanEval (164, official tests), a LiveCodeBench subset (219 problems with stdin/stdout tests), MBPP+ (378), AIME 2024 (30), ARC-Challenge (1,172), BBH (6,511), MMLU-Pro (12,032), MMLU (14,042), HellaSwag (10,042) and NQ-Open (3,610, normalised exact alias match). GSM-Symbolic adds 5,000 prompts as a separate robustness set. On GSM8K, for example, 1,281 Qwen and 1,288 Llama responses were verified, with 1,275 in the intersection. References are sampled four times per prompt at temperature 0.7 and top-p 0.95, keeping the earliest passing sample, and a Qwen3-30B-A3B mixture-of-experts generator supplies extra reference text.

The reasoning-distilled ladder behaves much like its base family. On the core Qwen-written references, R1-Distill-Qwen 1.5B reproduces 89.80-92.27% of tokens, compared with 91.86-95.24% for Qwen2.5-0.5B, and its most expensive 10% of tokens hold 67.19-74.76% of estimated FLOPs. Its unresolved rates are higher, 3.59-5.73% versus at most 0.76% for the Qwen panel. Its difficulty ordering correlates 0.255/0.379 with Qwen and 0.267/0.369 with OLMo on Qwen/Llama text, below the 0.322/0.417 between Qwen and OLMo.

Cross-family agreement on hard positions is positive on every benchmark, from 0.286 (MBPP+) to 0.440 (HumanEval) on Qwen text.

Topic: Verified-response corpus across twelve benchmarks. Evidence in paper: Section 4, Appendix A, Tables A1, A2.
Also asked as: How do reasoning-distilled models compare with their base family on token-level reproduction?

## Citation

```bibtex
@inproceedings{du2027token,
  title     = {What Does a Token Cost? A Mixture-of-Agents Measurement of Sufficient Per-Token Compute},
  author    = {Du, Zhixu and Han, Weijia and Li, Hai and Chen, Yiran},
  booktitle = {International Conference on Learning Representations (ICLR 2027)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.02491}
}
```

Index ID: zdu-md-84045b
