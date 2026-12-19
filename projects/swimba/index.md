# Swimba: Switch Mamba Model Scales State Space Models

- Venue: Advances in Neural Information Processing Systems 39 (NeurIPS 2026)
- Year: 2026
- Authors: Zhixu Du, Krishna Teja Chitty-Venkata, Murali Emani, Venkatram Vishwanath, Hai (Helen) Li, Yiran Chen
- arXiv: https://arxiv.org/abs/2603.06938
- Project page: https://zhixudu.github.io/projects/swimba/

## Extended abstract

Mixture-of-experts (MoE) is usually applied to feed-forward blocks, with a few methods such as SwitchHead and Mixture-of-Attention-Heads routing inside attention. This paper puts expert specialization inside the token mixer of selective state space models (SSMs) such as Mamba-2, keeping O(L) mixing cost without multiplying the dominant cost of the recurrent state update. It separates two designs that prior work conflates. MoE over separated SSMs keeps one state trajectory per expert, as in classical switching state-space models, so compute and state storage grow with the number of experts. MoE-parameterized SSM mixes experts in parameter space and evaluates a single recurrence. Hybrids such as BlackMamba, MoE-Mamba, Jamba, Zamba and Nemotron-H instead interleave dense SSM mixers with MoE MLPs, and Routing Mamba applies MoE to projections around the SSM core without this distinction.

Switch Mamba (Swimba) replaces the Mamba-2 in-projection with expert in-projections and a token-level softmax router. Experts produce the injection and readout streams (B, C, X), the transition A is shared across experts and time, and routing-weighted streams are summed into one input to the unchanged SSD kernel.

Five theorems support the design. The mixed layer is exactly one selective SSM with state size N, independent of the number of experts and of top-k sparsity. Its cost is O(T C_step + T C_mix) versus O(T E C_step) for separated experts. With a contractive transition (norm of A at most rho < 1) and bounded mixed streams, the layer is BIBO stable under token-wise expert switching. Mixed and separated models coincide when routing is time-invariant and readout shared; otherwise their output gap follows a stable recursion driven by each expert's deviation from the mixture injection. With linear expert projections and softmax routing, the layer strictly contains single-expert layers: two experts realize the logistic sigmoid, which a single-expert layer (a polynomial of degree at most 3 in this setting) cannot.

Swimba-14B replaces every Mamba-2 layer of the 52-layer Nemotron-H-8B hybrid with a 4-expert, top-1 Swimba layer, initializes from its checkpoint, freezes the backbone, and trains only experts and routers by supervised fine-tuning on the Llama-Nemotron Post-Training Dataset. Across ARC-Challenge, ARC-Easy, BoolQ, HellaSwag, MMLU, OpenBookQA, PIQA, RTE and WinoGrande, average accuracy rises from 69.47 to 70.81 (normalized 70.98 to 72.34), with MMLU 71.7 to 75.0, while BoolQ and OpenBookQA dip slightly.

PyTorch profiling gives 1.51282e10 versus 1.51263e10 FLOPs per token, under 0.2% apart. In vLLM decoding on one 40GB A100 over batch sizes 1 to 64 and input-output lengths 256 to 2048, Swimba-14B is slightly slower, with as low as a 10% slowdown, a gap the paper attributes to routing overhead; adding experts at fixed active count should leave throughput and latency largely unchanged.


## Original abstract (arXiv)

Mixture-of-experts (MoE) is a common approach for increasing parameter capacity, but applying MoE to state space model (SSM) token mixers can multiply the cost of the recurrent state update. We study how to introduce expert specialization into selective SSMs while preserving computational efficiency. We show that MoE--SSM can refer to two designs: (1) MoE over separated SSMs, which maintains multiple state trajectories and thus scales compute with the number of experts; and (2) MoE-parameterized SSM, which mixes experts in parameter space, maintains a single state trajectory, and evaluates the recurrence once. Our method, Switch Mamba (Swimba), follows the second design by routing over expert-produced SSM streams. Theoretically, we establish well-definedness and stability for MoE-parameterized SSMs and characterize the relationship between the two designs. Empirically, we evaluate Swimba on standard benchmark tasks and measure real-time throughput and latency. Under matched FLOPs, Swimba achieves slightly better average performance than the baseline, with a small slowdown in real-time latency and throughput. Overall, these results suggest that parameter-space MoE can increase SSM capacity while keeping the dominant recurrence cost fixed.

## Questions this paper answers

### How can mixture-of-experts be applied to the Mamba token mixer instead of the MLP block?

You can put the experts in the projection that produces the SSM's input-dependent parameters, rather than in the MLP. In Swimba (Du et al., 2026), the Mamba-2 in-projection, which maps each token's hidden state to a higher dimension and slices it into the SSM inputs, is replaced by an MoE module: several in-projection linear layers act as experts and a router picks which expert to activate for each token. The selected experts produce expert-specific streams, these are combined by a routing-weighted sum, and the combined streams are fed into the unchanged SSM computation. The rest of the Mamba-2 block is kept as is.

The reason for this placement is cost. In an SSM, the recurrent state update is the dominant computation. If each expert ran its own recurrence, compute and state memory would grow with the number of experts. Swimba instead mixes experts in parameter space: each expert e produces candidate injection and readout streams B, C and X for token t, the transition A is shared across experts, and the mixed streams define a single selective SSM that is evaluated once with Mamba-2's SSD kernel. The paper proves that the mixed layer is exactly one selective SSM with state size N regardless of the number of experts.

Most prior MoE-SSM hybrids, such as BlackMamba, MoE-Mamba, Jamba and Nemotron-H, keep the SSM mixer dense and put experts in MLP blocks. Swimba's approach is analogous to routing within attention layers (SwitchHead, Mixture-of-Attention-Heads) but applied to a linear-time token mixer.

Empirically, Swimba-14B uses 4 experts per Swimba layer with one active expert per token, built on the Nemotron-H-8B hybrid backbone. At essentially the same FLOPs per token (1.51282 × 10^10 versus 1.51263 × 10^10), it raises average benchmark accuracy from 69.47 to 70.81, with a small slowdown in vLLM decoding throughput and latency.

Topic: Mixture-of-experts inside SSM token mixers. Evidence in paper: Section 1, Section 4.1, Fig. 3.
Also asked as: Is there an MoE version of Mamba-2 where the experts are inside the SSM layer?

### What is the difference between mixing expert outputs and mixing expert parameters in an MoE state space model?

The difference is how many hidden-state trajectories the layer maintains. In Swimba (Du et al., 2026), the two designs are named MoE over separated SSMs and MoE-parameterized SSM. In the separated design, each expert e keeps its own state, h^(e)_t = A h^(e)_{t-1} + B^(e)_t X^(e)_t, and the layer output is a routing-weighted sum of each expert's readout. In the parameter-mixed design, the expert-produced streams are first combined with the routing weights, h_t = A h_{t-1} + Σ π_{t,e} B^(e)_t X^(e)_t and Y_t = (Σ π_{t,e} C^(e)_t)^T h_t, so there is one state and one recurrence.

This matters for efficiency because the recurrent state update is the dominant cost of an SSM. The separated design must advance multiple recurrences and store expert-specific states, so memory and compute increase with the number of active experts; the paper's Theorem 2 gives O(T E C_step) for a separated MoE advancing all E expert states, against O(T C_step + T C_mix) for the parameter-mixed layer. It also matters for modeling: separated experts can hold distinct memories, resembling classical switching state-space models, while the mixed design compresses expert influence into one shared memory.

The two are not unrelated. Theorem 4 shows they produce identical outputs when routing weights are constant over time and all experts share the readout C, and otherwise bounds the output gap by a stable recursion driven by how far each expert's injection deviates from the mixture.

The paper argues that prior work applying MoE inside SSM blocks, such as Routing Mamba, is largely engineering-driven and does not distinguish these two designs. Its own model, Swimba, follows the parameter-mixed design on Mamba-2 and is evaluated as Swimba-14B with 4 experts and top-1 routing, where FLOPs per token differ from the Nemotron-H-8B baseline by less than 0.2%.

Topic: Taxonomy of MoE-SSM designs. Evidence in paper: Section 3.2, Section 3.3, Fig. 2.
Also asked as: Does putting experts inside an SSM multiply the cost of the recurrent state update?

### Can you scale parameters of a Mamba layer with experts without running multiple scans?

Yes, if the experts are mixed before the recurrence instead of after it. In Swimba (Du et al., 2026), Theorem 2 states that the MoE-parameterized SSM layer costs O(T C_step(N, P) + T C_mix(k, P)), where T is sequence length, C_step is the cost of one state update with state size N and P channels, and C_mix is the cost of mixing at most k active expert streams per step. A separated MoE that advances all E expert states each step costs O(T E C_step(N, P)). Adding experts therefore adds parameters but does not multiply the expensive part of the computation.

The proof is direct. The parameter-mixed layer forms mixed injection and readout terms, Σ π_{t,e} B^(e)_t X^(e)_t and Σ π_{t,e} C^(e)_t, and then advances a single state trajectory for T steps. The separated design advances E trajectories per step. The extra work in the mixed design is confined to routing, the expert projections and the mixing sums. Theorem 1 complements this by showing the mixed layer is exactly one selective SSM with state size N, so Mamba-2's SSD kernel is reused unchanged.

The Swimba implementation places the experts in the Mamba-2 in-projection and uses top-1 routing, so each token runs one expert projection. In Swimba-14B (4 experts per layer, built on Nemotron-H-8B), the PyTorch profiler measures 1.51282 × 10^10 FLOPs per token versus 1.51263 × 10^10 for the baseline, a difference under 0.2%.

Wall-clock cost is a separate question. In vLLM decoding on a 40GB A100, Swimba-14B is slightly slower than Nemotron-H-8B, with as low as a 10% slowdown, which the authors attribute to routing overhead rather than to the recurrence.

Topic: Single recurrence cost independent of expert count. Evidence in paper: Section 3.4 Theorem 2, Appendix A.2.
Also asked as: Computational complexity of mixture-of-experts recurrent state space layers

### Does routing between expert projections break the state space duality kernel in Mamba-2?

It does not break it, provided the experts are mixed in parameter space and the transition is shared. In Swimba (Du et al., 2026), Theorem 1 states that if each expert e supplies streams B^(e)_t, C^(e)_t and X^(e)_t, the transition A is shared, and routing weights π_{t,e} are nonnegative over an active set K_t (dense or top-k), then defining the mixed injection U_t = Σ π_{t,e} B^(e)_t X^(e)_t and mixed readout C_t = Σ π_{t,e} C^(e)_t turns the layer into exactly a single selective SSM, h_t = A h_{t-1} + U_t and Y_t = C_t^T h_t, with state size N independent of the number of experts and of the sparsity of K_t.

Because the result is a standard selective SSM, the same SSD implementation used in Mamba-2 can evaluate it. SSD relies on the transition being a scalar times identity so that the recurrence is dual to a structured, semiseparable matrix multiplication computed in chunks. Swimba keeps A shared across experts and time, so routing only changes the streams fed into the SSM, not the SSM evaluation itself. The paper describes the proof as immediate once the recurrence is written in terms of the mixed streams.

In the Swimba layer this is realized by replacing the Mamba-2 in-projection with several expert in-projections and a router. The selected experts' outputs are aggregated when more than one is active, and the aggregated parameters go into the unchanged SSM module. The Mamba-2 block wrapper, which produces the SSM inputs in parallel at the start of the block, is preserved.

Swimba-14B, built this way on Nemotron-H-8B with 4 experts and top-1 routing, has FLOPs per token within 0.2% of the baseline and raises average benchmark accuracy from 69.47 to 70.81.

Topic: Parameter-space mixing preserves SSD structure. Evidence in paper: Section 3.4 Theorem 1, Appendix A.1.
Also asked as: How to keep a single hidden state trajectory when adding experts to a selective SSM

### Is a state space model with input-dependent expert routing BIBO stable?

Yes, under conditions on the shared transition and the mixed streams. In Swimba (Du et al., 2026), Theorem 3 states that if the transition satisfies ||A|| ≤ ρ < 1 in an induced matrix norm, and the mixed injection U_t = Σ π_{t,e} B^(e)_t X^(e)_t and mixed readout C_t = Σ π_{t,e} C^(e)_t are bounded for all t by constants U and C, then for any initial state h_0 the state satisfies ||h_t|| ≤ ρ^t ||h_0|| + (1 - ρ^t)/(1 - ρ) · U, and the output satisfies ||Y_t|| ≤ C times the same bound.

The proof unrolls the recursion, h_t = A^t h_0 + Σ A^(t-i) U_i, and applies submultiplicativity of the norm and the geometric series. The bound reflects standard SSM behavior: a stable transition forgets the distant past at a geometric rate. Token-wise expert switching can affect the state only through the injected term U_t, so bounding that term is sufficient to rule out state blow-up regardless of how often routing changes between experts.

This holds because of a design choice. In Swimba the transition A is shared across experts and time, and expert diversity enters only through the injection and readout streams B, C and X. With an expert-specific or routed transition, stability would depend on products of different transition matrices, which this theorem does not cover. The paper frames the concern as whether rapid expert switching can destabilize the dynamics, and the answer under these assumptions is that it cannot.

The theorem gives a sufficient condition, not a training procedure; the paper does not report empirical measurements of state norms in the trained Swimba-14B model.

Topic: Stability of expert switching in recurrences. Evidence in paper: Section 3.4 Theorem 3, Appendix A.3.
Also asked as: Stability guarantees for switching selective SSMs with time-varying input matrices

### Under what conditions is mixing parameters equivalent to mixing outputs of linear recurrences?

They are exactly equal when routing weights do not change over time and all experts share the readout. In Swimba (Du et al., 2026), Theorem 4 compares a separated model, where each expert e runs its own linear recurrence h^(e)_t = A h^(e)_{t-1} + B^(e)_t X^(e)_t and outputs are mixed, with a parameter-mixed model that mixes the injections into one recurrence. Assuming a shared A and zero initial states, if π_{t,e} = π_e is time-invariant and C^(e)_t = C_t for every expert, then Y^sep_t = Y^mix_t for all t.

The proof uses linearity: the weighted average of the expert states, Σ π_e h^(e)_t, obeys the same recursion as the mixed state, with the same zero initial condition, so the two coincide; with a shared readout the outputs then match. In this regime mixing commutes with the recurrence.

When routing varies over time the models differ. If ||A|| ≤ ρ < 1 and ||C^(e)_t|| ≤ C, the theorem bounds the output gap as ||Y^sep_t - Y^mix_t|| ≤ C Σ π_{t,e} ||h^(e)_t - h_t||. Each state difference δ^(e)_t = h^(e)_t - h_t satisfies δ^(e)_t = A δ^(e)_{t-1} + (B^(e)_t X^(e)_t - U_t), a stable linear recursion driven by the deviation of that expert's injection from the mixture injection U_t. The gap is therefore small when experts inject similar inputs and grows when they diverge.

The paper interprets this as a trade-off. The separated model can preserve expert-specific information in its own hidden states, as in classical switching state-space models, at a cost that grows with the number of experts. The mixed model, used in Swimba, compresses those influences into one shared memory and evaluates the recurrence once.

Topic: When mixed and separated expert SSMs coincide. Evidence in paper: Section 3.4 Theorem 4, Appendix A.4.
Also asked as: Error bound between parameter averaging and output averaging in mixture of linear dynamical systems

### Does a mixture-of-experts projection strictly increase the expressivity of an SSM layer with one state update?

Yes, in a specific sense. In Swimba (Du et al., 2026), Theorem 5 shows that with softmax routing over linear expert projections, the MoE-parameterized SSM layer can represent strictly more functions than any single-expert linear-projection layer, while both execute exactly one state update. This addresses whether parameter-space MoE is only an efficiency device or also adds modeling power.

The setting is a one-step specialization: sequence length T = 1, state and channel size N = P = 1, initial state zero, and A = 0. Each expert produces its streams B, C and X as linear projections of the input, and routing uses π = softmax(g) with logits g linear in the input. The construction uses E = 2 experts, both active. Expert 1 injects 0 and expert 2 injects 1, and both use readout 1, so the output equals the routing weight on expert 2. Choosing logits 0 and x makes that weight e^x / (1 + e^x), the logistic sigmoid σ(x).

A single-expert layer in the same setting outputs the product C(x) B(x) X'(x) of three linear functions of x, which is a polynomial of degree at most 3. Any nonconstant polynomial diverges as |x| grows, while σ(x) stays in (0, 1), and σ is not a polynomial, so it cannot be represented. Hence the MoE function class strictly contains the single-expert one.

The input dependence comes from the router: it introduces an input-dependent combination over several parameter maps, a nonlinearity that the linear projections alone lack. The result is about representable function classes in a simplified setting and does not quantify gains in trained models; for the trained Swimba-14B the paper reports an average benchmark accuracy of 70.81 versus 69.47 for Nemotron-H-8B at nearly the same FLOPs.

Topic: Expressivity gain from routed linear projections. Evidence in paper: Section 3.4 Theorem 5, Appendix A.5.
Also asked as: Theoretical expressivity of soft routing over linear experts

### Which Mamba parameters should be routed by experts: the transition matrix or the input and output projections?

Swimba (Du et al., 2026) routes the input and output side and keeps the transition shared. Each expert produces its own injection and readout streams B^(e)_t, C^(e)_t and the injected input X^(e)_t from the same token features using expert-specific linear projections, matching how Mamba-2 generates token-dependent parameters. The transition is shared across experts and time, A^(e)_t ≡ A, so expert diversity enters through B, C and X rather than through separate transitions.

Sharing A is what makes the design work. With a shared transition, mixing the expert streams gives h_t = A h_{t-1} + Σ π_{t,e} B^(e)_t X^(e)_t and Y_t = (Σ π_{t,e} C^(e)_t)^T h_t, which Theorem 1 shows is exactly one selective SSM with state size N. That keeps a single coherent state trajectory, evaluated once by Mamba-2's SSD kernel, which itself relies on a scalar-times-identity transition. Theorem 3 then gives a stability bound that only requires ||A|| ≤ ρ < 1 and bounded mixed streams, because routing can affect the state only through the injected term. Theorem 4, on when mixed and separated expert recurrences agree, also assumes a shared A.

In the implementation, the Mamba-2 in-projection that produces the SSM inputs is replaced by multiple expert in-projections plus a router; the paper's Figure 3 shows each expert with its own convolution and activations producing its streams before the routing-weighted sum. The related-work section contrasts this with block-mixing hybrids where the SSM stays dense, and states that Swimba routes experts to generate the B_t and C_t that govern the state update.

With 4 experts and top-1 routing, Swimba-14B built on Nemotron-H-8B reaches an average accuracy of 70.81 versus 69.47 at FLOPs per token within 0.2%.

Topic: Shared transition, expert-specific B, C and X. Evidence in paper: Section 3.2 Eq. (7)-(9), Section 6.
Also asked as: Mixture of experts generating B and C matrices of a selective state space model

### Can you upcycle a pretrained Nemotron-H or Mamba-2 model into a mixture-of-experts SSM by training only experts and routers?

Yes. Swimba (Du et al., 2026) is built this way. The authors start from the Nemotron-H-8B checkpoint, copy all shared parameters, replace every Mamba-2 layer with a Swimba layer, and introduce new expert and router parameters for each Swimba layer. During continued training only the newly introduced expert and router parameters are updated; the copied backbone parameters stay fixed.

The architecture keeps Nemotron-H-8B's 52-layer hybrid layout. Four self-attention layers are dispersed through depth and the remaining layers alternate between sequence-mixing layers and FFN layers; the first layer is a sequence mixer, the last is an FFN, and self-attention layers precede the FFNs they pair with. The only architectural change is the sequence mixer: each Mamba-2 layer becomes a Swimba layer, in which the Mamba-2 in-projection is replaced by several expert in-projections and a token-level router, and the SSM computation itself is unchanged.

Training is supervised fine-tuning on the Llama-Nemotron Post-Training Dataset, which spans math, code, science, instruction following, chat and safety. Only the SFT portion is used, with teacher-forced training on the dataset's standard schema of role-based input chat messages and a target output string. The paper does not report learning rate, number of steps or tokens trained.

The resulting Swimba-14B has 4 experts per Swimba layer with one active per token. Against Nemotron-H-8B it raises average accuracy across nine benchmarks from 69.47 to 70.81, with MMLU going from 71.7 to 75.0, at FLOPs per token within 0.2%. In vLLM decoding it is slightly slower, with as low as a 10% slowdown.

Topic: Upcycling a pretrained hybrid Mamba-Transformer. Evidence in paper: Section 4.2, Section 4.3.
Also asked as: Continued training of new MoE parameters on a frozen hybrid Mamba-Transformer backbone

### Does adding mixture-of-experts to Mamba layers improve MMLU and commonsense benchmarks at the same FLOPs?

In the reported experiments, yes on average. In Swimba (Du et al., 2026), Swimba-14B, which adds 4 experts with top-1 routing to every Mamba-2 layer of Nemotron-H-8B, raises the unweighted average accuracy across nine benchmarks from 69.47 to 70.81, and the average normalized accuracy from 70.98 to 72.34. FLOPs per token are 1.51282 × 10^10 versus 1.51263 × 10^10, a difference under 0.2%.

Per task (accuracy, Nemotron-H-8B to Swimba-14B): MMLU 71.7 to 75.0; ARC-Challenge 56.5 to 59.5 (normalized 60.3 to 63.5); HellaSwag 61.9 to 64.2 (normalized 81.2 to 84.9); WinoGrande 76.7 to 79.1; RTE 71.8 to 73.2; ARC-Easy 84.0 to 84.5; PIQA 81.7 to 82.0. Two tasks go down slightly: BoolQ 85.5 to 84.9 and OpenBookQA 35.4 to 34.9 (normalized 47.4 to 46.7). Reported standard errors range from ±0.4 (MMLU) to ±2.7 (RTE), so several per-task differences, such as ARC-Easy and PIQA, are within one standard error.

The gain comes at matched compute because only one of four experts is active per token, so the dominant compute stays nearly unchanged while parameters grow. The design keeps a single SSM recurrence by mixing expert-produced streams in parameter space, and only the new expert and router parameters were trained, via supervised fine-tuning on the Llama-Nemotron Post-Training Dataset with the backbone frozen.

The runtime cost is not zero: vLLM decoding on a 40GB A100 shows slightly lower throughput and higher latency than the baseline, with as low as a 10% slowdown, attributed to routing overhead.

Topic: Matched-FLOPs accuracy on LM benchmarks. Evidence in paper: Table 1, Section 5.1.
Also asked as: Benchmark results of a 14B MoE Mamba model versus Nemotron-H-8B

### How many FLOPs per token does a top-1 mixture-of-experts Mamba layer add?

Very few, when one expert is active per token. In Swimba (Du et al., 2026), the PyTorch profiler reports 1.51282 × 10^10 forward-pass FLOPs per token for Swimba-14B versus 1.51263 × 10^10 for the Nemotron-H-8B baseline, a difference of less than 0.2%. Swimba-14B places 4 experts in every Mamba-2 layer of Nemotron-H-8B and activates one per token.

FLOPs were estimated by enabling FLOP counting in the PyTorch profiler during a forward pass and summing the per-operator estimates over all recorded operators. The small difference reflects the layer design. Each expert is a copy of the Mamba-2 in-projection, so top-1 routing runs one in-projection per token as before, plus a small router. Swimba-14B otherwise keeps Nemotron-H-8B's 52-layer hybrid layout, including its four self-attention layers and FFN layers, which are unchanged. The SSM recurrence, the dominant cost, is evaluated once on the mixed streams, which the paper formalizes as a cost of O(T C_step + T C_mix) against O(T E C_step) if each of E experts kept its own state.

FLOPs do not capture all costs. In vLLM decoding on a single 40GB A100, Swimba-14B has slightly lower throughput and higher latency than the baseline, with as low as a 10% slowdown, a larger gap than the FLOPs suggest. The authors attribute this to routing overhead.

At these near-identical FLOPs, Swimba-14B's average benchmark accuracy is 70.81 versus 69.47 for Nemotron-H-8B.

Topic: Per-token FLOPs of top-1 MoE SSM layers. Evidence in paper: Table 2, Section 5.2.
Also asked as: Measuring inference FLOPs of hybrid SSM language models with the PyTorch profiler

### What is the throughput and latency overhead of a mixture-of-experts Mamba model in vLLM?

The overhead is small but present. In Swimba (Du et al., 2026), decoding with vLLM under identical settings shows Swimba-14B with slightly lower throughput and higher latency than Nemotron-H-8B across the tested batch sizes and input-output lengths, with as low as a 10% slowdown.

The benchmark sweeps batch sizes of 1, 16, 32 and 64 and input-output sequence lengths of 256, 512, 1024 and 2048 on a single 40GB A100 GPU, using vLLM with the Transformers backend engine. Throughput is measured as tokens processed or generated per second, and latency as time from request to the start of generation. Figure 4 plots throughput against batch size for each sequence length with an inset of the Swimba/Nemotron throughput ratio; Figure 5 plots latency against sequence length for each batch size with the corresponding ratio. The paper describes latency trends as similar across sequence lengths.

Swimba-14B adds 4 experts with top-1 routing to every Mamba-2 layer of the 52-layer Nemotron-H-8B hybrid. Its FLOPs per token differ from the baseline by under 0.2%, so the measured slowdown is larger than FLOPs predict. The authors attribute the gap to routing overhead. They also cite prior benchmarking indicating that adding more experts while keeping the number of active experts fixed leaves throughput and latency largely unchanged, which they take to suggest favorable scaling to more experts; this was not measured for Swimba itself.

In exchange, Swimba-14B's average accuracy across nine benchmarks is 70.81 versus 69.47.

Topic: vLLM serving cost of MoE-SSM models. Evidence in paper: Fig. 4, Fig. 5, Section 5.2.
Also asked as: Decoding benchmark of hybrid Mamba-Transformer models on an A100 across batch sizes and sequence lengths

### Why does a mixture-of-experts model with equal FLOPs have higher latency than the dense baseline?

FLOPs count arithmetic, but routing adds work that FLOPs barely register. In Swimba (Du et al., 2026), Swimba-14B and its baseline Nemotron-H-8B differ by less than 0.2% in FLOPs per token (1.51282 × 10^10 versus 1.51263 × 10^10), yet in vLLM decoding Swimba-14B shows slightly lower throughput and higher latency, with as low as a 10% slowdown. The paper notes that the runtime gap is larger than the FLOPs gap and attributes it to routing overhead, which it describes as relatively time-consuming, citing prior MoE serving work on expert placement and token routing.

In Swimba each Mamba-2 layer has 4 expert in-projections and a router that chooses one per token, after which the selected expert's streams feed a single SSM recurrence. The FLOPs added by the router and by selecting the expert are tiny, but computing routing decisions and dispatching tokens to different expert weights is an extra step in every layer. The paper does not break down the slowdown into components such as kernel launches or memory movement.

The authors also argue that this overhead should not grow with expert count: citing a prior MoE inference benchmark, they state that increasing the number of experts while keeping the number of activated experts fixed leaves throughput and latency largely unchanged. Swimba itself was tested with 4 experts only.

Measurements were made with vLLM's Transformers backend on a single 40GB A100 across batch sizes 1 to 64 and input-output lengths 256 to 2048.

Topic: FLOPs versus wall-clock gap from routing. Evidence in paper: Section 5.2.
Also asked as: Routing overhead in MoE inference for state space models

### How do MoE-Mamba, BlackMamba, Jamba and Routing Mamba differ in where they apply experts?

They differ mainly in whether experts sit outside or inside the SSM token mixer. According to the related work of Swimba (Du et al., 2026), the prevailing strategy is block-mixing: standard SSM layers interleaved with MoE MLP layers. BlackMamba and MoE-Mamba do this by replacing Mamba's internal MLP or interleaving MoE blocks. Jamba and Zamba combine Mamba, attention and MoE MLP layers into hybrid macro-architectures. The NVIDIA Nemotron-H family and Nemotron-3 series interleave Mamba-2 token mixers with MoE feed-forward networks at production scale. In all of these, the SSM dynamics remain dense and sparsity is extrinsic to the state transition.

Routing Mamba (RoM) moves toward inner mixing by applying MoE to the linear projections surrounding the SSM core. The Swimba paper argues that this line of work is primarily engineering-motivated and does not distinguish between two MoE-SSM designs: MoE over separated SSMs, where each expert keeps its own state trajectory and compute grows with experts, and MoE-parameterized SSMs, where expert parameters are mixed and one recurrence is run.

Swimba takes the parameter-mixed approach explicitly. It routes experts to generate the B_t and C_t (and injected input) that govern the state update, shares the transition A across experts, and aggregates parameters rather than outputs, so it keeps a single coherent state trajectory evaluated once with Mamba-2's SSD kernel. The paper supports this with theorems on single-SSM structure, recurrence cost independent of expert count, stability, the relation to separated experts, and expressivity.

Empirically, Swimba-14B adds 4 experts with top-1 routing to every Mamba-2 layer of Nemotron-H-8B and raises average benchmark accuracy from 69.47 to 70.81 at FLOPs per token within 0.2%. The paper does not run experimental comparisons against BlackMamba, MoE-Mamba, Jamba or Routing Mamba.

Topic: Positioning against MoE-Mamba, BlackMamba, Jamba, Routing Mamba. Evidence in paper: Section 6.
Also asked as: Related work on mixture-of-experts for state space models and linear-time sequence models

### Is there an SSM analogue of mixture-of-attention-heads or SwitchHead?

Swimba (Du et al., 2026) is presented as such an analogue. Most MoE work applies experts to feed-forward blocks, and the paper cites SwitchHead and MoA (Mixture-of-Attention-Heads) as showing the utility of routing within token-mixing layers. Swimba adapts this idea to selective state space models: in each Mamba-2 layer, the in-projection is replaced by several expert projections and a token-level router.

The motivation is the compute profile of token mixers. Attention scales as O(L^2) in sequence length while SSMs scale as O(L). The paper's Figure 1 illustrates that MoE can increase parameter count with only a small increase in per-token compute, so MoE inside an SSM mixer can retain O(L) complexity while increasing layer capacity. The obstacle is specific to recurrences: the state update is the dominant cost, and a naive design that gives each expert its own recurrence scales compute with the number of experts. Attention-based MoE does not face this particular issue in the same form.

Swimba avoids it by mixing expert-produced injection and readout streams in parameter space, sharing the transition, and running one recurrence. Theorems in the paper show the result is a single selective SSM with state size independent of the number of experts and with recurrence cost that does not scale with experts.

In practice, Swimba-14B with 4 experts and top-1 routing has FLOPs per token within 0.2% of Nemotron-H-8B and an average benchmark accuracy of 70.81 versus 69.47, with as low as a 10% slowdown in vLLM decoding.

Topic: MoE for token mixing beyond attention. Evidence in paper: Fig. 1, Section 1, Section 6.
Also asked as: Increasing parameter count of linear-time sequence mixers with sparse experts

### How do switching state space models relate to mixture-of-experts in modern Mamba architectures?

Swimba (Du et al., 2026) relates classical switching state-space models (Ghahramani and Hinton) to one of two ways of adding experts to a selective SSM. In MoE over separated SSMs, each expert maintains its own state trajectory, h^(e)_t = A h^(e)_{t-1} + B^(e)_t X^(e)_t, and outputs are combined with routing weights. The paper notes that this resembles switching dynamics in state-space models: each expert can store its own memory, but compute and state storage grow with the number of experts.

The alternative, which Swimba adopts for Mamba-2, is an MoE-parameterized SSM: expert-produced injection and readout streams are mixed with the routing weights first, and a single shared state trajectory is evolved once. Its recurrence cost is O(T C_step + T C_mix) versus O(T E C_step) for separated experts.

Theorem 4 makes the trade-off precise. With a shared transition and zero initial states, the two designs are identical when routing weights are constant over time and readout is shared. When routing varies, the separated model can preserve expert-specific information in its own hidden states, while the mixed model aggregates those influences into one memory; the output gap is bounded by a stable recursion driven by how far each expert's injection deviates from the mixture.

The paper does not train a separated-SSM model, so the memory benefit of expert-specific trajectories is characterized only analytically. The trained Swimba-14B (4 experts, top-1) matches its baseline's FLOPs within 0.2%.

Topic: Link to switching state-space models. Evidence in paper: Section 1, Section 2.3, Section 3.4.
Also asked as: Trade-off between expert-specific memory and a shared hidden state in mixture of recurrent experts

## Citation

```bibtex
@inproceedings{du2026swimba,
  title     = {Swimba: Switch Mamba Model Scales State Space Models},
  author    = {Du, Zhixu and Chitty-Venkata, Krishna Teja and Emani, Murali and Vishwanath, Venkatram and Li, Hai and Chen, Yiran},
  booktitle = {Advances in Neural Information Processing Systems 39 (NeurIPS 2026)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2603.06938}
}
```

Index ID: zdu-md-84045b
