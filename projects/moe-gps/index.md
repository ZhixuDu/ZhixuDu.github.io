# MoE-GPS: Guidlines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing

- Venue: NeurIPS 2025 Workshop on ML for Systems
- Year: 2025
- Authors: Haiyue Ma, Zhixu Du, Yiran Chen
- arXiv: https://arxiv.org/abs/2506.07366
- Project page: https://zhixudu.github.io/projects/moe-gps/
- OpenReview: https://openreview.net/forum?id=VCh5vBSxxb

## Extended abstract

In multi-GPU Mixture-of-Experts (MoE) inference, skewed token-to-expert routing overloads some GPUs. This paper studies prefill under tensor parallelism for attention and expert parallelism for FFN layers, leaving routing unchanged and treating decode balancing as secondary. It defines skewness as the token count of the most popular expert divided by the average per expert, and shows that FFN time scales with skewness and all-to-all communication with (N-1)·skewness/N^2 for N GPUs. Dynamic expert duplication, as in MoE-Prediction, Prophet, FlexMoE, SE-MoE and FasterMoE, replicates popular experts but must predict load before routing.

MoE-GPS is a framework that selects the prediction strategy minimizing end-to-end latency for a given model and hardware setup, summarized as a decision flow on whether communication is the bottleneck and whether imbalance is high. It extends the LLMCompass architectural simulator with expert-parallel communication, Mixtral support (grouped query attention, SwiGLU, sliding-window attention) and predictors of tunable accuracy and overhead. A greedy algorithm copies the most-used expert from the most-loaded to the least-loaded GPU, under memory and copy limits, until loads differ by at most one token. Prediction error maps to runtime through optimistic, typical ((1+ε) times average load) and pessimistic (N(1+ε)) cases; misrouting always adds communication.

Distribution-Only Prediction fits a per-layer multinomial by maximum likelihood offline, adding no runtime overhead and balancing FFN compute but not communication. On Mixtral 8x7B at sequence length 512, average skewness is 1.388 on MMLU, 1.402 on AlpacaEval and 1.990 on SST2, with estimation error rates of 1.80%, 0.98% and 16.00%. Token-to-Expert Prediction lets tokens skip the scatter step, saving FFN compute and communication; predictors range from global-frequency and token- or position-conditioned frequency models to a two-layer MLP and an LSTM with sparse attention. The accuracy-overhead tradeoff gives a U-shaped latency curve with its optimum at intermediate accuracy; higher skewness makes accuracy cheaper.

Simulated single-layer Mixtral 8x7B prefill on four A100 GPUs (batch size 1, sequence length 512), connected by NVLink 3.0 (2 TB/s) or PCIe 4.0 (32 GB/s), shows communication dominating under PCIe. Distribution-Only Prediction is fastest in most cases; at skewness 1.4, close to MMLU, it is 23% faster than the best Token-to-Expert configuration. Token-to-Expert Prediction pays off when skewness is high and communication costly, as with PCIe. Llama-MoE and Switch Transformer show similar trends, higher skewness, and prediction cost growing exponentially toward perfect accuracy.

Moving one FP16 Mixtral 8x7B expert takes about 0.1 ms over NVLink 3.0, less than attention runtime at batch 1 and sequence 512; over PCIe 4.0 the transfer can be hidden at modest workloads such as batch 16 and sequence 2K. For long sequences, MLP predictors hit an accuracy floor and LSTMs parallelize poorly, favoring Distribution-Only Prediction. Simulated prediction-to-inference overhead ratios match real GPU measurements.


## Original abstract (arXiv)

In multi-GPU Mixture-of-Experts (MoE) network, experts are distributed across different GPUs, which creates load imbalance as each expert processes different number of tokens. Recent works improve MoE inference load balance by dynamically duplicating popular experts to more GPUs to process excessive tokens, which requires predicting the distribution before routing. In this paper, we discuss the tradeoff of prediction strategies, accuracies, overhead, and end-to-end system performance. We propose MoE-GPS, a framework that guides the selection of the optimal predictor design under various system configurations, by quantifying the performance impact to system-level model runtime. Specifically, we advocate for Distribution-Only Prediction, a prediction strategy that only predicts overall token distribution which significantly reduces overhead compared to the traditional Token-to-Expert Prediction. On Mixtral 8x7B MMLU dataset, MoE-GPS suggests Distribution-Only Prediction which improves end-to-end inference performance by more than 23% compared with Token-to-Expert Prediction.

## Questions this paper answers

### How should I decide whether to predict per-token expert routing or just the expert load distribution for MoE serving?

Decide based on two questions: is inference bottlenecked by communication, and is the expert load highly imbalanced? Predicting only the load distribution across experts is preferred when skewness is low or communication is not a bottleneck. Predicting the expert of every token becomes worthwhile as skewness rises and when interconnect bandwidth is low, as with PCIe. This decision flow comes from MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025), which presents MoE-GPS, a framework that simulates end-to-end latency for a given model and hardware setup and picks the strategy with the lowest runtime.

Both strategies serve dynamic expert duplication, where popular experts are copied to more GPUs to absorb excess tokens; the copies must be placed before routing, so the load has to be predicted. Distribution-Only Prediction estimates the share of tokens each expert will receive per layer. It is computed offline, adds no runtime overhead and balances FFN compute, but tokens are still scattered randomly, so communication is unchanged. Token-to-Expert Prediction predicts each token's expert, so tokens can be sent directly to the right GPU and skip the scatter step, saving both FFN compute and communication. Its cost is a predictor whose overhead rises with accuracy, which gives a U-shaped latency curve with the optimum at intermediate accuracy.

In simulations of Mixtral 8x7B prefill on four A100 GPUs at batch size 1 and sequence length 512, Distribution-Only Prediction performs better in most cases. At skewness 1.4, a typical value close to the MMLU dataset, it achieves a 23% speedup over the best Token-to-Expert configuration. Token-to-Expert Prediction gains ground at higher skewness, where accurate predictions are cheaper, and under PCIe 4.0, where saved communication outweighs predictor cost.

MoE-GPS is built on the LLMCompass architectural simulator, extended with expert-parallel communication, Mixtral-style layers and predictors of tunable accuracy and overhead.

Topic: Choosing expert load predictors for MoE inference. Evidence in paper: Figure 1, Section 1, Section 4.
Also asked as: Is there a framework that selects the best expert prediction strategy for MoE load balancing given the GPU interconnect?

### Can I balance MoE experts across GPUs using only predicted expert frequencies instead of per-token routing predictions?

Yes, for balancing FFN compute. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) calls this Distribution-Only Prediction: estimate the proportion of tokens each expert will receive (for example, Expert 1 gets 75% of tokens) without saying which tokens, then duplicate popular experts so every GPU processes a similar number of tokens. It does not reduce communication, because tokens are still scattered randomly to GPUs after the attention all-reduce.

The estimate models expert selection in each MoE layer as a multinomial distribution and fits it by maximum likelihood: the probability of expert i in layer l is the number of tokens that activated expert i divided by the total number of tokens observed at that layer. With batched training data the estimate becomes a moving average. Because it is computed offline, it adds no prediction overhead at inference time. The authors treat each token's selection as an independent draw as an approximation, since routing is governed mainly by local token features.

Accuracy is measured as an error rate, the absolute gap between the train-set estimate and the test-set probability divided by 1/(number of experts), averaged over layers. On Mixtral 8x7B at sequence length 512, the error rate is 1.80% on MMLU, 0.98% on Alpaca Eval and 16.00% on SST2, whose routing is more skewed (average skewness 1.990 versus 1.388 and 1.402). Higher skewness leaves some experts with few tokens, which inflates their estimation error.

In simulated single-layer Mixtral 8x7B prefill on four A100 GPUs, Distribution-Only Prediction performs better than Token-to-Expert Prediction in most cases, with a 23% speedup over the best per-token configuration at skewness 1.4. Its advantage shrinks when communication dominates, as over PCIe, or when skewness is high.

Topic: Distribution-only prediction of expert load. Evidence in paper: Section 3.2.1, Section 4, Figure 6, Appendix A.
Also asked as: How accurate is a multinomial MLE estimate of expert activation frequencies across datasets?

### Does a more accurate MoE expert routing predictor always speed up inference once you count its overhead?

No. A more accurate token-to-expert predictor gives better expert placement, but its runtime overhead also grows, so end-to-end latency follows a U-shape over accuracy and the optimum typically sits at an intermediate accuracy. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) shows this for Mixtral 8x7B.

Token-to-Expert Prediction classifies, for each token, which expert it will be routed to, so tokens can be sent straight to the GPU hosting that expert, skipping the scatter step and balancing FFN compute. Predictors range from a global-frequency rule and token- or position-conditioned frequency tables to a two-layer MLP and an LSTM with sparse attention. In Figure 4, each point is one predictor: the x-axis is its accuracy, one y-axis is its overhead as a percentage of total MoE runtime measured on A100 GPUs, and the other is end-to-end performance simulated with LLMCompass on four NVLink-connected A100s at batch size 1 and sequence length 512. Overhead is fit with exponential functions of accuracy and performance with polynomial functions.

Skewness, the token count of the most popular expert divided by the average per expert, moves the optimum. For SST2 (skewness about 2.0), high accuracy is cheaper to reach than for MMLU and Alpaca Eval (about 1.4), so the sweet spot shifts toward higher accuracy. In the full latency breakdown (Figure 6), Token-to-Expert curves across accuracies from 0.5 to 0.95 are U-shaped at every skewness level.

Because of this overhead, Distribution-Only Prediction, which estimates only per-expert token shares offline with no runtime cost, is 23% faster than the bottom of the Token-to-Expert U-curve at skewness 1.4. On Llama-MoE and Switch Transformer, the complexity needed to approach perfect prediction grows exponentially.

Topic: Accuracy vs overhead of token-to-expert routing predictors. Evidence in paper: Section 3.2.2, Figure 4, Figure 6.
Also asked as: What is the optimal accuracy for a token-to-expert predictor used for expert placement?

### How does PCIe vs NVLink bandwidth change the best MoE load balancing strategy?

Interconnect bandwidth changes which load balancing strategy is fastest. With a high-bandwidth interconnect such as NVLink, communication is not the bottleneck and predicting only the expert load distribution is usually preferred. With a low-bandwidth interconnect such as PCIe, communication dominates layer latency, and predicting each token's expert becomes attractive because it removes communication. This is a central finding of MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025).

The mechanism is in what each strategy saves. In expert parallelism, tokens are sent to the GPUs that host their experts and then shuffled back after the FFN. Per-GPU communication scales as (N-1) times skewness divided by N squared for N GPUs, where skewness is the token count of the most popular expert over the per-expert average. Distribution-Only Prediction duplicates popular experts to balance FFN compute but leaves token scattering random, so communication is unchanged. Token-to-Expert Prediction lets each token go directly to the GPU holding its predicted expert, skipping the scatter step and cutting both FFN compute and communication, at the cost of predictor overhead.

The study simulates single-layer Mixtral 8x7B prefill on four A100 GPUs with NVLink 3.0 (2 TB/s) or PCIe 4.0 (32GB/s). FFN and attention latencies stay the same across interconnects, but PCIe makes communication the dominant bottleneck. Overall, Distribution-Only Prediction performs better in most simulated cases, for example a 23% speedup over the best Token-to-Expert configuration at skewness 1.4. Figure 7 plots Distribution-Only savings minus the best Token-to-Expert savings across four bandwidth settings, including 600GB/s and 64GB/s plus two settings that represent mixed interconnects such as traffic across NVLink domains.

The paper's takeaway: Token-to-Expert Prediction is particularly beneficial under low-bandwidth interconnects like PCIe and at higher skewness, where accurate prediction is cheaper.

Topic: Interconnect bandwidth decides the prediction strategy. Evidence in paper: Section 4, Figure 6c/6d, Figure 7.
Also asked as: When does reducing all-to-all communication matter more than balancing FFN compute in expert parallel inference?

### How do I quantify expert load imbalance in MoE inference and relate it to latency?

A simple measure is skewness: the number of tokens routed to the most popular expert divided by the average number of tokens per expert under an even split. A perfectly balanced layer has skewness 1. If one of four experts receives 75% of tokens while the average share is 25%, skewness is 3. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) defines this metric and relates it directly to latency under expert parallelism.

Under expert parallelism each GPU hosts one or a few experts, so the GPU with the most popular expert sets the pace. Skewness only affects FFN compute and the communication around it, since attention is not routed. FFN computation usually saturates the GPU, so the bottleneck FFN runtime grows by a factor of the skewness. For communication on a fully connected multi-GPU system, a balanced distribution requires each GPU to move (N-1)/N squared of the tokens, assuming random placement after scatter; with skew, the most-loaded GPU receives more, and communication time scales to (N-1) times skewness over N squared. The same amount of communication occurs again in the all-to-all shuffle after the FFN.

Skewness also affects prediction for expert duplication. Higher skewness makes token-to-expert prediction easier, so high accuracy costs less overhead. It makes estimates of the per-expert token distribution less accurate, because rarely used experts receive few tokens and their estimates are noisy. On Mixtral 8x7B at sequence length 512, average skewness is 1.388 on MMLU, 1.402 on Alpaca Eval and 1.990 on SST2, with distribution estimation error rates of 1.80%, 0.98% and 16.00%.

In simulated Mixtral 8x7B prefill on four A100 GPUs, the paper sweeps skewness from 1.0 to 2.2 and shows FFN and FFN communication latency rising with it.

Topic: Routing skewness metric and its effect on prediction. Evidence in paper: Section 2, Table 1, Section 3.2.2, Section 4.
Also asked as: Does a more skewed expert distribution make expert routing easier or harder to predict?

### How imbalanced is Mixtral 8x7B expert routing on different datasets?

Mixtral 8x7B routing is moderately imbalanced on general benchmarks and more imbalanced on SST2. Measured at sequence length 512 and averaged across batches, skewness (tokens on the most popular expert divided by the average tokens per expert) is 1.388 on MMLU, 1.402 on Alpaca Eval and 1.990 on SST2. A skewness of 1 would mean perfectly balanced experts. These measurements are reported in MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025).

The same study checks how stable the per-expert distribution is between training and test data. It fits a multinomial distribution per MoE layer by maximum likelihood on the training split, where each expert's probability is its token count divided by total tokens, and compares it with the empirical test-split probabilities. The error rate is the absolute difference divided by 1/(number of experts), averaged over layers. For datasets without a dedicated test split, the training set is randomly split 80% to 20%. Results: 1.80% on MMLU, 0.98% on Alpaca Eval and 16.00% on SST2.

So for MMLU and Alpaca Eval the expert distribution transfers well from train to test, while SST2's higher skewness comes with a much larger error. The authors explain that greater skewness leaves some experts underused; with few tokens, their estimates are noisier and contribute disproportionately to the error. Lower error led to better simulated system performance when used to guide expert duplication.

The skewness level also shapes load balancing choices: at higher skewness, per-token routing prediction becomes cheaper to make accurate. On Llama-MoE and Switch Transformer, the same datasets generally show higher skewness than on Mixtral, due to different routing decisions.

Topic: Expert routing skew across MMLU, AlpacaEval, SST2. Evidence in paper: Section 3.2.1, Table 1.
Also asked as: Is expert activation distribution stable between train and test splits for MoE models?

### What is a simple algorithm to replicate hot experts across GPUs to equalize token load?

A simple approach is iterative: copy the most-used expert from the most-loaded GPU to the least-loaded GPU, move half of the load gap over, and repeat until all GPUs process nearly the same number of tokens. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) gives this procedure as Algorithm 1 for dynamic expert duplication in MoE inference.

The inputs are a token-to-expert map f, the memory capacity of each GPU, an initial expert placement P (which experts live on which GPUs), and a maximum number of copies per expert. First, each token is assigned to the lowest-indexed GPU that hosts its expert, and the load L of each GPU is counted. While the most-loaded GPU exceeds the least-loaded GPU by more than one token, the algorithm sets the transfer amount to the ceiling of half the load difference, then picks the expert on the most-loaded GPU that serves the most tokens there. If that expert is not already on the least-loaded GPU, has fewer copies than the limit, and fits in that GPU's memory, its weights are copied and the placement is updated. The first transfer-amount tokens of that expert are then reassigned to the least-loaded GPU and both loads are updated. The output is a balanced placement and a token dispatch.

In the paper's framing, the predicted distribution is used before routing to decide where to duplicate experts, and the authors assume prediction and placement happen every batch. Other systems use intervals ranging from every single batch to every 10 minutes. Copy cost is modest: moving one FP16 Mixtral 8x7B expert takes about 0.1 ms over NVLink 3.0 and can be hidden behind attention computation.

With accurate predictions this procedure balances FFN compute; prediction errors leave residual imbalance, which the paper models separately.

Topic: Greedy expert duplication and placement algorithm. Evidence in paper: Section 3.1, Algorithm 1.
Also asked as: How do I compute expert placement and token dispatch given a predicted token-to-expert map?

### How do expert routing misprediction errors translate into load imbalance latency on multi-GPU systems?

Prediction errors translate into residual load imbalance on the GPU that ends up with the most tokens. With error rate ε, the typical case assumes errors spread evenly across GPUs, so the most-loaded GPU processes up to (1+ε) times the average token count. In the pessimistic case all errors land on one GPU, which then handles up to N(1+ε) times the average for N GPUs. In the optimistic case the errors do not hurt balance at all. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) uses this three-case model, with the typical case as the default in its simulations.

The error rate ε is defined per strategy. For Token-to-Expert Prediction, which predicts each token's expert, ε is 1 minus accuracy. For Distribution-Only Prediction, which predicts only each expert's share of tokens, ε is the averaged L1 distance over the number of experts. Using ε = 0.1 as an example, the optimistic case corresponds to predicting 85% of tokens for an expert that actually receives 75%, where duplication still yields perfect balance. The pessimistic case is unlikely but bounds performance degradation.

Communication is treated differently from compute. Under expert parallelism with Token-to-Expert Prediction, tokens are sent directly to the GPU of their predicted expert, and any misrouted token must trigger an extra inter-GPU transfer. Communication cost therefore always increases with prediction error, and no optimistic case exists for it. The typical-case assumption is applied to communication as well.

In the simulations, this error rate scales the runtime of the GPU that processes the most tokens. For example, the measured distribution estimation error rates for Mixtral 8x7B are 1.80% on MMLU, 0.98% on Alpaca Eval and 16.00% on SST2, and lower error led to better simulated performance.

Topic: Modeling prediction error impact on runtime. Evidence in paper: Section 3.3, Figure 5.
Also asked as: Worst-case vs average-case model of predictor error for MoE expert placement

### Is there a simulator for MoE inference latency with expert parallelism and load imbalance?

Yes. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) extends LLMCompass, a block-level simulator for large language model inference validated with silicon measurements, to model MoE inference with expert parallelism, load imbalance and expert prediction. The framework built on it, MoE-GPS, estimates end-to-end latency for a given model and hardware configuration without access to a real cluster.

The authors added three capabilities. MoE and expert parallelism support models expert-parallel communication and FFN workloads, including the effect of skewed token routing. Mixtral support integrates grouped query attention and SwiGLU activations and adds sliding window attention. Prediction strategy modeling evaluates Distribution-Only Prediction (per-expert token shares) and Token-to-Expert Prediction (per-token routing) with tunable accuracy and overhead. The frequency of prediction and expert placement is configurable by averaging overhead over multiple batches.

Simulations cover a single Transformer layer and model GEMM, communication and element-wise operations. The reported metric is single-layer prefill latency (time to first token) for Mixtral 8x7B on four A100 GPUs, fully connected by NVLink 3.0 (2 TB/s) or PCIe 4.0 (32GB/s), with batch size 1 and sequence length 512. Llama-MoE and Switch Transformer are also simulated. Other topologies such as mesh, torus or tree could be modeled by changing the topology implementation.

The authors note limits. LLMCompass does not support FlashAttention, so attention runtimes are conservatively overestimated. The simulator is throughput-oriented and assumes at least one hardware unit is saturated, which small batches and short sequences may not achieve. Compared against actual GPU measurements of model and predictor inference, absolute runtimes differ but the relative overhead between prediction and inference is consistent, so predictor overhead is reported as a ratio of simulated runtime.

Topic: Simulating MoE expert parallelism with LLMCompass. Evidence in paper: Section 3.4, Section 5.
Also asked as: How can I estimate MoE prefill time-to-first-token across interconnects without GPU cluster access?

### What model architectures can predict which MoE expert a token will be routed to?

Expert routing can be predicted with models ranging from frequency tables to small neural networks. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) frames the task as multi-class classification, predicting for each token the expert the MoE router will select, and compares four kinds of predictor for Mixtral 8x7B.

The probability model always predicts the expert with the highest global frequency in the training data, ignoring token identity and position. The conditional probability model conditions on either the token index or the token's position and predicts the expert most often selected for that index or position, capturing per-token or per-position biases. The neural predictors take token embeddings as input and are trained on pairs of embeddings and expert activations with cross-entropy loss and the Adam optimizer until convergence, with inputs padded to 512 tokens and a separate classifier head per MoE layer. The feed-forward predictor is a lightweight two-layer MLP: a linear projection of the 4096-dimensional Mixtral embedding to a 128-dimensional hidden space with ReLU, a second linear layer, and per-layer linear heads producing 8 expert logits. The recurrent predictor compresses embeddings from 4096 to 128 dimensions with ReLU, feeds them to a 2-layer LSTM with hidden size 64, applies sparse attention over the LSTM outputs, adds a residual connection to a feedforward transform of the compressed input, and uses per-layer linear classifiers.

Choosing among them is a tradeoff between accuracy and overhead. Higher accuracy improves expert placement but costs runtime, producing a U-shaped latency curve with the optimum at intermediate accuracy. For longer sequences, MLP predictors stay parallelizable but hit a lower bound on achievable accuracy, while LSTMs are in principle sequence-length agnostic but parallelize poorly across devices. Under long sequences, predicting only per-expert token shares may be preferable.

Topic: Lightweight neural predictors of expert routing. Evidence in paper: Section 3.2.2, Appendix B, Section 5.
Also asked as: Can token ID or position alone predict expert selection in Mixtral?

### Why does expert parallelism cause load imbalance in MoE prefill and how does it affect all-to-all communication?

Expert parallelism places each expert on a specific GPU, so when routing is skewed, the GPU hosting the most popular expert receives the most tokens. That GPU then determines both the FFN compute time and the communication time of the layer. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) analyzes this for MoE inference prefill.

The analyzed setup uses tensor parallelism for attention and expert parallelism for FFN layers. Tensor parallelism for attention avoids duplicating the KV cache for adjacent tokens when a sequence is split across GPUs, and ring all-reduce is used for its communication. Expert parallelism for the FFN has two advantages over tensor parallelism: it reduces communication latency by a factor of the number of devices, and it avoids splitting each expert into narrower matrices that would lower Tensor Core utilization. The price is load imbalance.

The paper quantifies imbalance with skewness, the token count of the most popular expert divided by the average per expert. Because FFN computation typically saturates the GPU, the bottleneck FFN runtime grows by a factor of the skewness. For communication on fully connected GPUs, a perfectly balanced layer requires each GPU to move (N-1)/N squared of the tokens, with N GPUs and random placement after scatter. With skew, the GPU holding the popular expert receives more tokens, and communication time scales to (N-1) times skewness over N squared. The same amount of communication occurs again in the all-to-all shuffle after the FFN layers. For example, if one of four experts gets 75% of tokens, skewness is 3.

The paper focuses on prefill and does not alter token-to-expert mappings. Decode processes far fewer tokens at once and is latency-critical, so load balancing there is treated as secondary.

Topic: Load imbalance in MoE prefill under TP plus EP. Evidence in paper: Section 2, Figure 2.
Also asked as: Analytical model of all-to-all communication cost under skewed expert routing

### Is per-batch dynamic expert replication too expensive due to weight movement?

Not necessarily. Moving one duplicated expert's weights is small enough to hide behind attention computation in common settings. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) estimates that, for Mixtral 8x7B, each FP16 expert holds about 4,096 x 14,336 x 2 x 2 bytes of weights, and that if one expert is sent and received per GPU per layer, the transfer takes about 0.1 ms over NVLink 3.0 at 2 TB/s. That is less than the attention layer runtime at batch size 1 and sequence length 512.

The copy can overlap with attention because expert weights are static across inputs, so they do not depend on the current batch's activations. In the paper's design, a pre-trained predictor runs before attention in each layer to decide which experts to duplicate, and attention is compute-bound at moderate batch sizes. Over a slower link, PCIe 4.0 at 32 GB/s, the duplication latency can still be hidden with modest increases in workload, for example batch size 16 and sequence length 2K, which the authors describe as the low end of practical inference workloads. Expert prefetching or pipelined movement between layers could reduce the cost further.

This estimate supports the paper's assumption of prediction and placement every batch. Prior systems choose intervals from every single batch to every 10 minutes to trade movement overhead against balancing effectiveness, and the simulator can model less frequent placement by averaging overhead over multiple batches.

The question matters because dynamic duplication only pays off if its own communication does not offset the gains from balancing FFN load across GPUs.

Topic: Hiding expert weight transfer behind attention. Evidence in paper: Section 5.
Also asked as: Can expert weight migration be overlapped with attention computation in MoE inference?

### Do expert load balancing insights from Mixtral transfer to Switch Transformer or Llama-MoE?

Largely yes. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) repeats its simulations on Llama-MoE and Switch Transformer with the same datasets (MMLU, Alpaca Eval, SST2) and hardware (four A100 GPUs connected by NVLink or PCIe), and reports that the trends and insights are similar to those for Mixtral 8x7B.

The core insights concern dynamic expert duplication, where popular experts are copied across GPUs using a prediction of expert load. Predicting only the per-expert token distribution balances FFN compute with no runtime overhead. Predicting each token's expert additionally saves communication but adds predictor overhead that grows with accuracy, giving a U-shaped latency curve. On both additional models, more complex predictors reach higher accuracy at higher overhead, which hurts FFN layer performance.

Two differences appear. The datasets generally show higher skewness, the token count of the most popular expert divided by the per-expert average, on both models than on Mixtral, due to different routing decisions. Very high prediction accuracy is also harder to obtain: the required predictor complexity grows exponentially as prediction approaches perfect. In Figures 8 and 9, results where predictor overhead exceeds half of the original layer latency are omitted.

The paper also argues architectural differences do not change the picture. Llama-MoE shares Mixtral's SwiGLU FFN but lacks sliding-window attention, and Switch Transformer uses ReLU in the FFN without grouped query attention. DeepSeek, which uses multi-head latent attention, is discussed but not simulated. Across these, FFN layers remain a substantial part of runtime and expert duplication yields consistent benefits. Scaling from Mixtral 8x7B to 8x22B is described as changing absolute latency but not the qualitative trends.

Topic: Generalization to Llama-MoE and Switch Transformer. Evidence in paper: Appendix C, Figure 8, Figure 9, Section 5.
Also asked as: How hard is it to predict expert routing at high accuracy for different MoE models?

### What fraction of MoE layer latency is communication vs FFN compute on A100 with PCIe vs NVLink?

Over PCIe, communication becomes the dominant component of MoE layer latency; over NVLink, with far higher bandwidth, it does not dominate in the same way. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) shows this in a component breakdown of simulated single-layer Mixtral 8x7B prefill on four A100 GPUs (Figure 6). Fractions are presented as stacked bars rather than as numbers in the text.

The breakdown has five parts: attention layers, attention communication (ring all-reduce after tensor-parallel attention), FFN compute, FFN communication (expert-parallel token scatter and all-to-all shuffle), and predictor overhead when a prediction strategy is used. Interconnects are NVLink 3.0 at 2 TB/s and PCIe 4.0 at 32GB/s, with batch size 1, sequence length 512 and all Mixtral components including a 4K sliding window, grouped query attention and SwiGLU. FFN and attention latencies are the same across interconnects, while PCIe's limited bandwidth makes communication the bottleneck.

Routing skewness, the token count of the most popular expert over the per-expert average, is swept from 1.0 to 2.2. FFN compute grows with skewness because the most-loaded GPU sets the pace, and FFN communication scales as (N-1) times skewness over N squared for N GPUs. Distribution-Only Prediction reduces FFN compute but leaves communication unchanged and adds no overhead. Token-to-Expert Prediction reduces both FFN compute and communication but adds overhead. Across configurations, FFN latency reductions from prediction are largely independent of skewness, because mispredictions are measured against a perfectly balanced reference.

Two caveats affect the absolute split: attention runtimes are conservatively overestimated because the simulator lacks FlashAttention, and small workloads can underutilize Tensor Cores.

Topic: Prefill latency breakdown of Mixtral 8x7B. Evidence in paper: Section 4, Figure 6.
Also asked as: Per-component latency breakdown for Mixtral prefill on 4 GPUs

### What existing systems dynamically replicate popular experts for MoE load balancing?

Several systems mirror popular experts on additional GPUs to offload excess tokens. MoE-GPS: Guidelines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing (Ma et al., 2025) lists MoE-Prediction, which observes highly skewed token-to-expert distributions and predicts them to guide expert placement, and Prophet, FlexMoE, SE-MoE and FasterMoE, which propose specific strategies for dynamic expert duplication. These systems differ in how often they predict and move experts, with intervals ranging from every single batch to every 10 minutes, to balance overhead against effectiveness.

Training-time methods address a different stage. During training, routing can be changed, so auxiliary load balancing and expert biasing constrain the router toward even loads and can achieve near-perfect balance. In inference, the token-to-expert mapping is fixed by the trained router; discarding or re-routing excess tokens on popular experts could improve balance but at the cost of model accuracy. Inference-time duplication instead keeps routing unchanged and moves capacity to where tokens go, which requires predicting the load before routing.

Some related lines of work are treated as orthogonal: predicting token-to-expert mappings to offload experts to CPU memory when GPU memory is limited, buffers that store the hottest experts, and expert activation correlation models.

The MoE-GPS paper does not propose another duplication system. It provides a framework, built on an extended LLMCompass simulator, for choosing the prediction strategy that feeds duplication: Distribution-Only Prediction (per-expert token shares, estimated offline) or Token-to-Expert Prediction (per-token routing, with overhead that rises with accuracy). In simulated Mixtral 8x7B prefill on four A100 GPUs, Distribution-Only Prediction gives a 23% speedup over the best Token-to-Expert configuration at skewness 1.4, while Token-to-Expert Prediction helps more under PCIe and high skewness.

Topic: Positioning among expert duplication systems. Evidence in paper: Section 2, Section 3.1.
Also asked as: Difference between training-time MoE load balancing losses and inference-time expert duplication

## Citation

```bibtex
@inproceedings{ma2025moe,
  title     = {MoE-GPS: Guidlines for Prediction Strategy for Dynamic Expert Duplication in MoE Load Balancing},
  author    = {Ma, Haiyue and Du, Zhixu and Chen, Yiran},
  booktitle = {NeurIPS 2025 Workshop on ML for Systems},
  year      = {2025},
  url       = {https://arxiv.org/abs/2506.07366}
}
```

Index ID: zdu-md-84045b
