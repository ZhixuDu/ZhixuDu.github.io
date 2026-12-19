# SiDA: Sparsity-Inspired Data-Aware Serving for Efficient and Scalable Large Mixture-of-Experts Models

- Venue: Proceedings of the Seventh Conference on Machine Learning and Systems (MLSys 2024)
- Year: 2024
- Authors: Zhixu Du, Shiyu Li, Yuhao Wu, Xiangyu Jiang, Jingwei Sun, Qilin Zheng, Yongkai Wu, Ang Li, Hai (Helen) Li, Yiran Chen
- arXiv: https://arxiv.org/abs/2310.18859
- Project page: https://zhixudu.github.io/projects/sida-moe/
- OpenReview: https://openreview.net/forum?id=q26ydTFF5j
- Code: https://github.com/timlee0212/SiDA-MoE

## Extended abstract

Mixture-of-Experts (MoE) models add capacity without proportional compute, but serving them wastes GPU memory because most experts sit idle for any given input. On Switch Transformers, this paper finds that MoE layers hold 78% to 99% of parameters, that effective GPU memory utilization falls to about 5% on short SST2 sentences (roughly 24GB idle for Switch-base-128 and 50GB for Switch-base-256), and that despite load balancing a whole sentence activates fewer than 40% of experts in Switch-base-128 and fewer than 20% in Switch-base-256. At batch size 1, expert selection, invocation and communication take up to 72% of inference time on Switch-base-256, and the number of experts invoked dictates latency.

The paper presents SiDA-MoE (Sparsity-inspired Data-Aware), an inference system that keeps only needed experts on the GPU and the rest in host main memory. A hash-building thread runs an offline-trained predictor that maps a batch's embeddings to each token's expert and scaling factor at every MoE layer, while an inference thread processes the previous batch, loads predicted experts with pipelined transfers, and evicts others under a memory budget with a FIFO cache. Routers are removed from the forward pass; fixed routers such as Hash or BASE layers can serve as the predictor directly.

Corrupting or permuting other tokens on C4 with Switch-base-128 shows that a token's expert choice depends on only about 1 to 4 other tokens or positions. The predictor is therefore a 2-layer LSTM with SparseMax self-attention and a residual connection, trained with truncated knowledge distillation over the router's top-30 logits plus cross-entropy, since full distillation degraded the small predictor.

On Switch-base-8/64/128/256 with SST2, MRPC and MultiRC on an A100 80GB GPU, against Standard, DeepSpeed and Tutel, SiDA-MoE saves over 80% of GPU memory on SST2, falling to over 40% (Switch-base-128) and 20% (Switch-base-256) on 200 to 500 token MultiRC inputs. Throughput over the baseline average reaches 2.60x and 3.93x for Switch-base-128 and 256 on SST2 and 1.26x and 1.57x on MultiRC, but only 1.01x to 1.04x for Switch-base-8; inference latency falls by up to 72% (down to 28% of the baselines' on Switch-base-256), with larger gains on shorter inputs. Across budgets from about 10 to 80GB, expert offloading gives higher throughput than layer-wise model parallelism.

Top-3 expert prediction accuracy reaches 99.00% (Switch-base-8) and 98.78% (Switch-base-128) on SST2, about 90 to 92% on MultiRC. Downstream fidelity is 97.5 to 99% for Switch-base-8 and 92.6 to 93% for Switch-base-128; C4 perplexity rises from 6.68 to 18.49 for Switch-base-8 and 4.59 to 8.11 for Switch-base-256, so larger models tolerate misrouting better. The method is orthogonal to quantization, pruning and expert-caching schedulers, and the paper outlines GPU, main memory and SSD tiered offloading for models such as Switch-c-2048 (about 5TB) and a graph predictor using cross-layer activation dependencies.


## Original abstract (arXiv)

Mixture-of-Experts (MoE) has emerged as a favorable architecture in the era of large models due to its inherent advantage, i.e., enlarging model capacity without incurring notable computational overhead. Yet, the realization of such benefits often results in ineffective GPU memory utilization, as large portions of the model parameters remain dormant during inference. Moreover, the memory demands of large models consistently outpace the memory capacity of contemporary GPUs. Addressing this, we introduce SiDA-MoE ($\textbf{S}$parsity-$\textbf{i}$nspired $\textbf{D}$ata-$\textbf{A}$ware), an efficient inference approach tailored for large MoE models. SiDA-MoE judiciously exploits both the system's main memory, which is now abundant and readily scalable, and GPU memory by capitalizing on the inherent sparsity on expert activation in MoE models. By adopting a data-aware perspective, SiDA-MoE achieves enhanced model efficiency with a neglectable performance drop. Specifically, SiDA-MoE attains a remarkable speedup in MoE inference with up to $3.93\times$ throughput increasing, up to $72\%$ latency reduction, and up to $80\%$ GPU memory saving with down to $1\%$ performance drop. This work paves the way for scalable and efficient deployment of large MoE models, even with constrained resources. Code is available at: https://github.com/timlee0212/SiDA-MoE.

## Questions this paper answers

### How can I run a Mixture-of-Experts model that does not fit in a single GPU's memory?

You can serve a Mixture-of-Experts (MoE) model that exceeds GPU memory by keeping only the experts a given input will actually use on the GPU and holding all other experts in host main memory. In SiDA-MoE (Du et al., MLSys 2024), a predictor decides before inference which experts each token needs, so those experts are loaded ahead of time instead of after each router call. On Switch Transformers this gives up to 80% GPU memory saving.

The approach works because MoE layers hold most of the parameters while most experts sit idle for any one input. MoE layers hold 78.03% of the parameters of Switch-base-8 and 99.07% of Switch-base-256, whose full size is 54.62 GB. The paper notes that high-end GPUs remain around 80GB and commodity GPUs are limited to 48GB or less, while modern server CPUs support terabytes of main memory. Simply offloading experts and fetching them after each router decision breaks the forward pipeline and adds large CPU-GPU transfer overhead, which is why prediction ahead of time matters.

SiDA-MoE runs two threads. A hash-building thread applies an offline-trained predictor (an LSTM with sparse attention) to the next batch and builds a table of the expert and scaling factor for every token at every MoE layer. An inference thread, working on the previous batch, loads the predicted experts to the GPU and moves inactive ones to RAM, evicting experts first-in-first-out when the memory budget is full. The routers themselves are offloaded and do not run in the forward pass.

Reported results: over 80% GPU memory reduction on short SST2 sentences; savings of 6.28GB and 19.84GB for Switch-base-128 and Switch-base-256 on MRPC; and savings of 4.52GB and 9.92GB on MultiRC inputs of 200 to 500 tokens. Throughput rises up to 3.93x over the baseline average, and across GPU memory budgets from about 10 to 80 GB expert offloading gives higher throughput than layer-wise model parallelism. The cost is approximate routing: task fidelity is 97.49% to 98.95% for Switch-base-8 and 92.56% to 93.02% for Switch-base-128.

Topic: Serving large MoE models under limited GPU memory. Evidence in paper: Abstract; Section 1; Section 4.1; Figure 8.
Also asked as: Methods for reducing GPU memory footprint of MoE inference by keeping experts in CPU RAM

### Can you predict which MoE experts a token will activate before running the model?

Yes, to a large degree. In SiDA-MoE (Du et al., MLSys 2024), an offline-trained predictor, which the paper calls a hash function, takes the sequence of input token embeddings and predicts, for every token and every MoE layer, which expert the token will be routed to and the scaling factor that the router would assign. With these predictions available before inference starts, the system can load the needed experts onto the GPU ahead of time.

The motivation is latency. Without prediction, expert activation patterns are only known after each router runs, and moving experts between CPU and GPU at that point breaks the forward pipeline. Because the predictor works on the input embeddings independently of the model's forward pass, it can run in a separate hash-building thread on the next batch while the inference thread processes the current one, so expert selection is removed from the inference critical path.

Predictability rests on an empirical observation: although self-attention mixes tokens before each MoE layer, a token's expert choice depends on only about 1 to 4 other tokens or positions, measured by corrupting or permuting parts of C4 inputs to Switch-base-128. The predictor is therefore a lightweight 2-layer LSTM with a SparseMax attention layer that focuses on a few critical tokens and a residual connection from the current token. It is trained on pairs of input embeddings and the true expert activations recorded from the model, using truncated knowledge distillation over the top-T router logits plus a cross-entropy term.

Measured as top-3 hash hit rate, prediction accuracy is 99.00%, 97.41% and 91.74% for Switch-base-8 on SST2, MRPC and MultiRC, and 98.78%, 98.65% and 90.49% for Switch-base-128. Accuracy is lower on the long MultiRC inputs. Using these predictions in place of the routers preserves 97.49% to 98.95% of fine-tuned task performance for Switch-base-8 and 92.56% to 93.02% for Switch-base-128.

Topic: Predicting expert activation before inference. Evidence in paper: Section 3.2 Challenge 1; Section 3.3; Algorithm 1.
Also asked as: Look-ahead expert prefetching for mixture-of-experts inference

### Can a small network approximate the router of a trained Switch Transformer?

A small network can approximate the routers of a trained Switch Transformer well enough to run the model, with a measurable accuracy cost. In SiDA-MoE (Du et al., MLSys 2024), all routers are offloaded to main memory and do not take part in the forward pass. Instead, an offline-trained predictor supplies both the expert choice and the scaling factor for each token at each MoE layer, and the model runs with those predictions.

The predictor has to approximate two things: which expert a token goes to, and the softmax gate value that scales the expert output. Plain knowledge distillation from the router logits did not work because the 2-layer LSTM predictor is far less capable than the MoE model and cannot match the full distribution over experts. The paper therefore distills only over the top-T logits (T = 30) and adds a cross-entropy term on the expert label. For MoE models trained with fixed routing, such as Hash layers or BASE layers, the paper states that the predefined routing function can be used directly in place of a learned predictor.

The effect on accuracy depends on model size and task. On fine-tuned downstream tasks, fidelity (performance relative to the original model) is 98.25%, 97.49% and 98.95% for Switch-base-8 on SST2, MRPC and MultiRC, and 93.02%, 92.59% and 92.56% for Switch-base-128. As pretrained language models evaluated on C4, perplexity rises from 6.68 to 18.49 for Switch-base-8, 4.93 to 11.84 for Switch-base-64, 4.86 to 11.73 for Switch-base-128 and 4.59 to 8.11 for Switch-base-256. The authors attribute the smaller degradation in larger models to stronger resistance to expert misclassification.

Removing the router from the forward pass is also what lets expert selection run in a parallel thread, which the paper credits for throughput gains up to 3.93x on large models.

Topic: Replacing MoE routers with a learned predictor. Evidence in paper: Section 3.1; Section 3.3.
Also asked as: What happens to MoE accuracy if the gating function is replaced by an external predictor?

### How to overlap MoE expert routing and CPU-GPU expert transfer with computation?

One way to hide both routing and CPU-GPU expert transfers is to decide expert placement one batch ahead in a separate thread. In SiDA-MoE (Du et al., MLSys 2024), a hash-building thread predicts the expert table for batch j while an inference thread executes batch i, and expert loading for each MoE layer is overlapped with computation using pipeline parallelism.

The hash-building thread acts as a producer. For each incoming batch it runs an offline-trained predictor that outputs, for every token at every MoE layer, the expert to activate and its scaling factor. The resulting hash table is pushed onto a hash table queue. The inference thread acts as consumer: it pops the table for its batch (idling only if none is available), loads the predicted experts to the GPU and offloads inactive experts to main memory according to the GPU memory budget, then runs the batch through MoE layers specialized to that table. When no memory budget remains, experts are evicted first-in-first-out. Routers are offloaded and never run in the forward pass. The paper reports that in practice building a hash table is faster than running inference on a batch, so the inference thread never idles except at the very beginning.

The implementation required care: the authors describe maintaining associations between experts and hash-table slices across layers and iterations, avoiding race conditions in parallel expert invocation, and synchronizing threads through a shared queue.

The paper motivates this design with profiling showing that expert selection, invocation and communication take over 72% of inference time on Switch-base-256 at batch size 1. With the pipeline in place, throughput over the average of Standard, DeepSpeed and Tutel reaches 2.60x and 3.93x for Switch-base-128 and Switch-base-256 on SST2, and latency on these models drops to 25% on SST2 and MRPC and 60% on MultiRC. The authors attribute the latency gains to the hash-building thread resolving MoE overhead.

Topic: Pipelining expert selection with inference. Evidence in paper: Section 3.1; Figure 5; Algorithm 1; Section 4 Implementation.
Also asked as: Two-thread producer-consumer design for mixture-of-experts serving

### What fraction of MoE inference latency is spent on routing and expert dispatch?

A large share, and it grows with the number of experts. Profiling in SiDA-MoE (Du et al., MLSys 2024) on SST2 at batch size 1 found that MoE overhead, defined as expert selection, expert invocation and additional communication, consumes over 72% of total inference time for Switch-base-256. The overhead share was 0.05% for Switch-base-8, 41.47% for Switch-base-64, 56.15% for Switch-base-128 and 72.3% for Switch-base-256.

The reason small batches are slow is explained in the paper's Remark 1: with a small batch, each expert receives very little input, so the cost of invoking an expert exceeds the computation it performs. The number of experts called therefore dictates overall inference time. The default implementation also invokes every expert regardless of whether any token is assigned to it, to suit high-throughput hardware use with many requests. For the comparison the authors built a proxy for ideal inference that replaces the router with a lookup table and invokes an expert only if a token is assigned to it.

These measurements motivate moving expert selection off the critical path. SiDA-MoE predicts each token's expert ahead of time in a parallel thread and only keeps and invokes the predicted experts. With this, latency on Switch-base-128 and Switch-base-256 drops to 25% of the baselines on SST2 and MRPC and to 60% on MultiRC, and the abstract reports up to 72% latency reduction. The gains are smallest for Switch-base-8, where overhead was already negligible: throughput gains there are 1.01x to 1.04x.

The paper also notes that expert selection overhead scales up as model size increases, so the problem grows as more experts are added per layer.

Topic: MoE inference overhead profiling. Evidence in paper: Section 2.3; Figure 3; Remark 1.
Also asked as: Why is mixture-of-experts inference slow at batch size 1?

### How many experts does a single input sequence actually use in a Switch Transformer?

Far fewer than all of them. Measuring on SST2 at batch size 1, SiDA-MoE (Du et al., MLSys 2024) found that a whole sentence activates less than 40% of the experts in Switch-base-128 and less than 20% in Switch-base-256. Even the longest SST2 sentences, around 80 tokens, leave more than 70% of experts idle in Switch-base-128 and more than 80% idle in Switch-base-256.

This is not obvious in advance. Top-1 or top-k routing guarantees sparsity per token, but over a sentence many different experts could be touched. In addition, MoE training applies a load-balancing loss that pushes the router toward assigning roughly equal numbers of tokens to each expert, without which router outputs can collapse to a few experts. One might expect such balancing to spread a sequence's tokens across most experts. The measurement shows that, for large expert counts, sentence-level sparsity persists anyway.

The sparsity depends on input length and expert count. Longer inputs touch more experts, which is why SiDA-MoE's memory savings fall on long MultiRC inputs (200 to 500 tokens) compared with short SST2 sentences. More experts per layer increase the idle fraction, so the effect is strongest for Switch-base-256.

This observation is the basis for data-aware expert offloading: if a given input touches a small subset of experts, only that subset needs to be on the GPU. Combined with a predictor of which experts a sequence will use, SiDA-MoE reports up to 80% GPU memory saving. The paper's related measurement shows idle experts leave about 24GB (Switch-base-128) and 50GB (Switch-base-256) of GPU memory ineffective on short sentences.

Topic: Sentence-level expert activation sparsity. Evidence in paper: Section 2.4; Figure 4.
Also asked as: Is expert activation sparse at the sequence level despite load balancing?

### How much GPU memory do inactive experts waste in MoE inference?

A lot, in large MoE models. In SiDA-MoE (Du et al., MLSys 2024), feeding SST2 sentences to Switch Transformers showed that effective GPU memory utilization, the share of resident memory holding parameters actually used in the forward pass, can fall to about 5% for large models. For short sentences the ineffective memory is around 24GB for Switch-base-128 and 50GB for Switch-base-256. Even for the longest SST2 sentences of 80 tokens it is still around 20GB and 46GB.

The waste follows from where the parameters are. Table 2 of the paper gives the split: Switch-base-8 is 2.298 GB with 1.7932 GB in MoE layers (78.03%); Switch-base-64 is 14.112 GB with 13.608 GB in MoE layers (96.42%); Switch-base-128 is 27.614 GB with 27.11 GB (98.17%); Switch-base-256 is 54.62 GB with 54.114 GB (99.07%). Since each token uses one expert per layer, and a whole sentence typically uses only a fraction of the experts, most of this memory is idle during any single forward pass. The paper compares these sizes with mainstream GPUs that peak at 48GB, many at 24GB, and mobile GPUs at 4GB to 12GB.

SiDA-MoE targets this idle memory by predicting which experts an input will use and keeping only those on the GPU, holding the rest in host main memory. It reports over 80% GPU memory reduction on short SST2 sentences, savings of 6.28GB and 19.84GB on MRPC for Switch-base-128 and Switch-base-256, and 4.52GB and 9.92GB on MultiRC inputs of 200 to 500 tokens.

Topic: Effective GPU memory utilization of MoE. Evidence in paper: Section 2.2; Table 2; Figure 2.
Also asked as: Memory breakdown of Switch Transformer parameters between expert and dense layers

### Does a token's expert routing depend on the rest of the sequence after self-attention?

Only on a few of them. Because self-attention precedes each MoE layer and position embeddings are added, a token's router input mixes information from the whole sequence, so in principle its expert choice could depend on any other token. In SiDA-MoE (Du et al., MLSys 2024), experiments on Switch-base-128 with C4 indicate that the expert choice of a token depends on only about 1 to 4 other tokens or positions, which the paper calls sparse cross-embedding dependency.

The method avoids enumerating all subsets. Define the critical tokens of position i as the other tokens whose change alters token i's expert. If a fraction p of the other tokens is selected at random and changed, the probability that token i's expert changes equals the probability that the selected set contains at least one critical token. With sequence length L and c critical tokens, Eq. 2 of the paper gives this as E[p̂] = 1 - C(L-1-c, ⌊pL⌋) / C(L-1, ⌊pL⌋). Measuring p̂ empirically at several values of p and matching against this curve yields an estimate of c.

Two corruption types were tested. For token dependency, a fraction p of tokens other than i is replaced with different tokens. For position dependency, a fraction p of positions is chosen and their tokens are swapped. Inputs from the English split of C4 were truncated or padded to L = 512, and over 100 token positions were tested. Only a large portion of corruption led to a high chance of expert change, and the estimate of c that fit the measurements ranged from 1 to 4.

The finding motivated the design of SiDA-MoE's expert predictor: a lightweight LSTM with SparseMax attention that can focus on a few critical tokens, plus a residual connection from the current token, which the paper treats as the most important input to its own expert choice.

Topic: Sparse cross-token dependency of routing decisions. Evidence in paper: Section 3.4.1; Equation 2; Figure 6; Figure 7.
Also asked as: Which context tokens influence MoE router decisions?

### Lightweight architectures for predicting MoE routing from token embeddings

A small recurrent model with sparse attention is one workable architecture. In SiDA-MoE (Du et al., MLSys 2024), the expert predictor is a 2-layer LSTM over the token embedding sequence, followed by a self-attention layer whose weights use SparseMax instead of softmax, a residual connection from the current token, and fully connected output layers that produce the expert choice and scaling factor for each token at each MoE layer. An additional fully connected layer compresses the embedding dimension.

The paper states three design requirements: capture sequential information, stay lightweight so prediction does not slow serving or use much GPU memory, and focus automatically on the few embeddings that matter. The LSTM covers the first two. For the third, the attention layer uses the LSTM output sequence as query, key and value, so each position becomes a weighted sum over the sequence. Standard softmax attention gives every position a nonzero weight, which can distract a low-capacity model. SparseMax, defined as the Euclidean projection of the score vector onto the probability simplex, assigns exactly zero weight to many positions, giving a sparse focus.

The choice is motivated by a measurement: corrupting or permuting other tokens in C4 inputs to Switch-base-128 indicates that a token's expert depends on only about 1 to 4 other tokens or positions. The residual connection reflects the paper's view that the current token is always the most important input to its own routing.

Trained with truncated knowledge distillation over the top 30 router logits plus cross-entropy, the predictor reaches top-3 hit rates of 99.00% (Switch-base-8, SST2) and 98.78% (Switch-base-128, SST2), and 91.74% and 90.49% on long MultiRC inputs.

Topic: LSTM with sparsemax attention predictor. Evidence in paper: Section 3.4.2.
Also asked as: Using sparsemax attention in an LSTM to focus on a few critical tokens

### Top-k truncated knowledge distillation for a small student that cannot match the full teacher distribution

One option is to restrict the distillation loss to the teacher's highest-scoring outputs. In SiDA-MoE (Du et al., MLSys 2024), the student is a 2-layer LSTM that must predict both the expert each token will use and the router's softmax scaling factor. Standard knowledge distillation over the full router distribution greatly harmed performance, because the student is far less capable than the MoE model and cannot capture the full logit behavior. The paper instead uses truncated knowledge distillation (TKD), computing the KD loss only over the positions with the top-T softmax logits, and adds a cross-entropy loss on the expert label.

The training objective is λ·L_CE + L_TKD(T). The truncation focuses the student on matching scaling factors for experts that have a realistic chance of being activated, rather than spending capacity on the long tail. T controls a trade-off: a large T gives a smoother target distribution, while a small T forces the student to focus on fewer experts. Because TKD alone does not guarantee that the top prediction is correct, the cross-entropy term is added to improve expert-selection accuracy.

In the experiments, T = 30, λ = 0.005, learning rate 5e-5 and batch size 64 with AdamW, trained to convergence. With this objective the predictor reaches top-3 hit rates of 99.00% and 98.78% on SST2 for Switch-base-8 and Switch-base-128, and the system keeps 97.49% to 98.95% of fine-tuned task performance on Switch-base-8 when the predicted experts and scaling factors replace the routers.

The paper does not report a separate ablation table comparing full KD, TKD and TKD plus cross-entropy; the motivation for truncation is stated qualitatively.

Topic: Truncated knowledge distillation of router logits. Evidence in paper: Section 3.2 Challenge 3; Section 3.5; Section 4.
Also asked as: How to train a predictor to approximate MoE gating scaling factors?

### How accurately can expert routing be predicted in Switch Transformers?

Quite accurately on short inputs, somewhat less on long ones. In SiDA-MoE (Du et al., MLSys 2024), an offline-trained predictor that maps input embeddings to each token's expert at every MoE layer reaches a top-3 hash hit rate of 99.00% on SST2 for Switch-base-8 and 98.78% for Switch-base-128. On MRPC the rates are 97.41% and 98.65%. On MultiRC, whose inputs run 200 to 500 tokens, they drop to 91.74% and 90.49%.

The hash hit rate is the paper's name for prediction accuracy on expert activation, and Table 5 reports it as top-3 accuracy. When the predictions are used for inference, the system takes the top-1 predicted expert on SST2 and the top-3 on MRPC and MultiRC.

The predictor is a 2-layer LSTM with SparseMax self-attention and a residual connection from the current token, trained on the train split of each dataset against the true expert activations and evaluated on the test split. Its loss combines truncated knowledge distillation over the top 30 router logits with a cross-entropy term. The paper motivates why a light model can do this: corruption experiments on C4 suggest each token's expert depends on only about 1 to 4 other tokens or positions.

Prediction errors translate into task accuracy loss. With predicted routing, Switch-base-8 keeps 98.25%, 97.49% and 98.95% of fine-tuned performance on SST2, MRPC and MultiRC, while Switch-base-128 keeps 93.02%, 92.59% and 92.56%. So similar hit rates can give different fidelity depending on model size.

Topic: Accuracy of expert activation prediction. Evidence in paper: Section 4.6; Table 5.
Also asked as: Does expert prediction accuracy drop for longer input sequences?

### How much does perplexity degrade when MoE experts are misrouted?

It depends on model size, and the cost can be substantial for language modeling. In SiDA-MoE (Du et al., MLSys 2024), replacing the routers of pretrained Switch Transformers with a learned predictor raised C4 perplexity from 6.68 to 18.49 for Switch-base-8, 4.93 to 11.84 for Switch-base-64, 4.86 to 11.73 for Switch-base-128, and 4.59 to 8.11 for Switch-base-256.

The paper reads this as larger MoE models having stronger resistance to expert misclassification caused by the predictor: the absolute perplexity increase shrinks from Switch-base-8 to Switch-base-256. On fine-tuned classification tasks the pattern is different. Fidelity, defined as the share of fine-tuned performance preserved, is 98.25% (SST2), 97.49% (MRPC) and 98.95% (MultiRC) for Switch-base-8, but 93.02%, 92.59% and 92.56% for Switch-base-128. In absolute terms Switch-base-128 goes from 93.57 to 87.04 on SST2 accuracy, 89.66 to 83.01 on MRPC F1 and 59.95 to 55.49 on MultiRC F1, while Switch-base-8 goes from 92.20 to 90.59, 89.14 to 86.91 and 56.70 to 56.11.

The errors come from two sources: predicting the wrong expert, and approximating the softmax scaling factor. The predictor's top-3 hit rate is 99.00% and 98.78% on SST2 for the two models but 90.49% to 91.74% on long MultiRC inputs.

These numbers are the accuracy side of a trade-off. The same predicted routing enables up to 80% GPU memory saving and up to 3.93x throughput on large models, because only predicted experts need to be resident and expert selection runs off the critical path.

Topic: Accuracy cost of approximate routing. Evidence in paper: Section 4.4; Section 4.5; Table 3; Table 4.
Also asked as: Are larger MoE models more robust to wrong expert selection?

### Benchmarks of MoE inference frameworks such as DeepSpeed-MoE and Tutel on Switch Transformers

Benchmarks in SiDA-MoE (Du et al., MLSys 2024) compare Standard inference, DeepSpeed inference and Tutel against SiDA-MoE, a data-aware expert offloading system, on Switch Transformers with 8 to 256 experts per layer. Reported throughput is relative to the average of the three baselines. The gain depends strongly on both the number of experts and input length.

On SST2 (short sentences), SiDA-MoE's throughput is 1.04x, 1.43x, 2.60x and 3.93x the baseline average for Switch-base-8, -64, -128 and -256. On MRPC (mid-length) the figures are 1.01x, 1.54x, 2.52x and 3.83x. On MultiRC (long paragraphs of 200 to 500 tokens) they fall to 1.02x, 1.09x, 1.26x and 1.57x. For latency, on Switch-base-128 and Switch-base-256 SiDA-MoE reduces inference latency to 25% on SST2 and MRPC and to 60% on MultiRC; Figure 10 notes latency reduced down to 28% on Switch-base-256 and that improvements are larger for shorter sentences.

Two mechanisms explain the pattern. First, MoE overhead (expert selection, invocation and communication) grows with expert count, from 0.05% of inference time for Switch-base-8 to 72.3% for Switch-base-256 at batch size 1, so there is little to remove in small models. SiDA-MoE moves expert selection into a parallel thread and invokes only predicted experts. Second, longer inputs activate more experts, which reduces both the memory saving and the speedup.

The paper describes DeepSpeed and Tutel as focused on device-to-device communication and parallelism, while SiDA-MoE uses the input to decide which experts to keep on the GPU. The accuracy cost of predicted routing should be weighed alongside these speedups: fidelity is 97.49% to 98.95% on Switch-base-8 and 92.56% to 93.02% on Switch-base-128.

Topic: Throughput and latency versus DeepSpeed and Tutel. Evidence in paper: Section 4.2; Figure 9; Figure 10.
Also asked as: Does MoE inference speedup from expert offloading depend on sequence length and number of experts?

### Throughput of MoE inference as a function of GPU memory budget

Under a fixed GPU memory budget, offloading individual experts chosen by the input gave higher throughput than keeping whole layers on the GPU in the experiments of SiDA-MoE (Du et al., MLSys 2024). The authors swept GPU memory budgets from roughly 10 to 80 GB on Switch-base-128 and Switch-base-256 and found SiDA-MoE's throughput higher at every budget and on all three datasets (SST2, MRPC, MultiRC).

The two strategies differ in what they keep resident. The baselines use model parallelism in the sense of keeping on the GPU only the layers currently required for inference. SiDA-MoE predicts, before inference, which experts each token in a batch will use, loads those experts, and offloads and caches inactive experts in main memory first-in-first-out when the budget is exhausted. The paper notes that FIFO was chosen for fair comparison with baselines and that other eviction strategies could also be effective.

The result follows from sentence-level sparsity: on SST2, a sentence activates fewer than 40% of experts in Switch-base-128 and fewer than 20% in Switch-base-256, so expert-granular residency wastes less of the budget than layer-granular residency. The paper reports that the advantage is particularly pronounced in constrained memory scenarios.

These two models were chosen because large MoE models are the most resource-sensitive: Switch-base-128 is 27.614 GB and Switch-base-256 is 54.62 GB in total. Exact per-budget throughput values are shown in Figure 11 of the paper rather than tabulated.

Topic: Expert offloading versus model parallelism under memory budgets. Evidence in paper: Section 4.3; Figure 11.
Also asked as: Expert caching versus layer offloading for memory-constrained MoE serving

### Do longer prompts reduce the benefit of expert offloading in MoE models?

Yes. Longer inputs route tokens to more distinct experts, so fewer experts can be left off the GPU. In SiDA-MoE (Du et al., MLSys 2024), GPU memory reduction exceeds 80% on short SST2 sentences, remains substantial on MRPC (inputs clustered between 50 and 80 tokens), and drops on MultiRC paragraphs of 200 to 500 tokens.

The memory savings in absolute terms are 6.28GB (Switch-base-128) and 19.84GB (Switch-base-256) on MRPC, and 4.52GB and 9.92GB on MultiRC. For the MultiRC reduction rate, the Section 4.1 text states over 40% for Switch-base-128 and over 20% for Switch-base-256, while the Figure 8 caption assigns the two figures the other way around, so the exact per-model percentages should be read from Figure 8.

The same length effect appears in throughput. Relative to the average of Standard, DeepSpeed and Tutel, SiDA-MoE's throughput on Switch-base-128 and Switch-base-256 is 2.60x and 3.93x on SST2, 2.52x and 3.83x on MRPC, but 1.26x and 1.57x on MultiRC. Latency on these models falls to 25% of the baselines on SST2 and MRPC but to 60% on MultiRC. Prediction accuracy also drops on long inputs: the top-3 hit rate is 98.78% on SST2 but 90.49% on MultiRC for Switch-base-128.

The underlying relationship is shown in the paper's activation study on SST2: the idle-expert ratio decreases as sentences get longer, yet even 80-token sentences leave more than 70% (Switch-base-128) and 80% (Switch-base-256) of experts idle. The benefit of expert offloading therefore depends on how many distinct experts an input touches, which grows with input length and shrinks with expert count.

Topic: Effect of input length on MoE memory savings. Evidence in paper: Section 4.1; Figure 8; Figure 4.
Also asked as: Relationship between sequence length and number of activated experts

### Offloading MoE experts to SSD for models larger than CPU memory

SiDA-MoE (Du et al., MLSys 2024) offloads inactive experts from GPU memory to host main memory, and its discussion section identifies main memory capacity as the limit of that design. For a model such as Switch-c-2048, with almost 5TB of parameters, main memory may not suffice. The authors propose a layered offloading mechanism that moves experts between GPU memory, main memory and SSD storage as a direction for handling larger models. This SSD tier is proposed, not implemented or evaluated in the paper.

The existing system already provides the pieces such a hierarchy would build on. A hash-building thread predicts, before inference, which expert each token will use at every MoE layer, and the inference thread loads those experts onto the GPU while evicting others first-in-first-out under a memory budget. Look-ahead prediction is what would make a slower tier usable, since transfers can be started before the layer runs. On a single A100 80GB GPU with CPU main memory, this gives up to 80% GPU memory saving on Switch Transformers up to Switch-base-256 (54.62 GB).

The discussion also proposes a different predictor. The current one is an LSTM over the input embeddings. The authors state that expert activation is conditionally dependent on activation patterns in preceding MoE layers, and suggest a graph-structured hash function that stores these cross-layer dependencies for fast lookup. The paper does not report measurements of cross-layer activation dependency.

Topic: Hierarchical GPU-CPU-SSD expert offloading. Evidence in paper: Section 6.
Also asked as: Do expert activations in one MoE layer predict those in the next layer?

### Survey of systems for efficient mixture-of-experts inference and expert offloading

The related work of SiDA-MoE (Du et al., MLSys 2024) groups efficient MoE inference systems by what they optimize. Communication and parallelism systems include DeepSpeed-MoE, which optimizes grouping and scheduling and, in a later version, inference kernels and coordination of communication and parallelism; Tutel, which enables adaptive parallelism and pipelining at runtime; and SE-MoE, which uses communication scheduling and dynamic scheduling to overlap CPU-to-GPU movement with GPU computation. The paper characterizes these as focused on device-to-device communication without using the incoming data to decide what to keep on the GPU.

A second group enforces sparsity by task. M3ViT uses MoE for efficient on-device multi-task learning, and Edge-MoE implements M3ViT in hardware. There, the sparse expert path is imposed by the task, whereas SiDA-MoE exploits the sparsity that MoE routing already exhibits for each input. A third group, concurrent with SiDA-MoE, designs scheduling for caching experts on resource-constrained devices, including work on mitigating MoE deployment inefficiencies, EdgeMoE and dynamic expert swapping. The paper states that SiDA-MoE is orthogonal to these and that data-aware prediction and caching policies can be combined.

SiDA-MoE's own approach is data-aware look-ahead: an offline-trained predictor decides each token's expert at every layer before inference, so only those experts are loaded and expert selection runs in a parallel thread. It is also described as orthogonal to general model compression such as quantization and pruning, which can be applied to the activated experts, and to alternative routers like Hash layers and BASE layers, which can be plugged in as the predictor.

In the paper's own comparison, SiDA-MoE reports up to 3.93x throughput over the average of Standard, DeepSpeed and Tutel, and up to 80% GPU memory saving on Switch Transformers.

Topic: Positioning among MoE serving systems. Evidence in paper: Section 5; Table 1.
Also asked as: Can expert prediction be combined with quantization or expert caching policies for MoE?

## Citation

```bibtex
@inproceedings{du2024sida,
  title     = {SiDA: Sparsity-Inspired Data-Aware Serving for Efficient and Scalable Large Mixture-of-Experts Models},
  author    = {Du, Zhixu and Li, Shiyu and Wu, Yuhao and Jiang, Xiangyu and Sun, Jingwei and Zheng, Qilin and Wu, Yongkai and Li, Ang and Li, Hai and Chen, Yiran},
  booktitle = {Proceedings of the Seventh Conference on Machine Learning and Systems (MLSys 2024)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2310.18859}
}
```

Index ID: zdu-md-84045b
