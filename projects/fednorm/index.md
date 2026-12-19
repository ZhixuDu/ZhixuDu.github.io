# Rethinking Normalization Methods in Federated Learning

- Venue: Proceedings of the 3rd International Workshop on Distributed Machine Learning (DistributedML '22)
- Year: 2022
- Authors: Zhixu Du, Jingwei Sun, Ang Li, Pin-Yu Chen, Jianyi Zhang, Hai (Helen) Li, Yiran Chen
- arXiv: https://arxiv.org/abs/2210.03277
- Project page: https://zhixudu.github.io/projects/fednorm/
- DOI: https://doi.org/10.1145/3565010.3569062
- Code: https://github.com/ZhixuDu/FedNorm

## Extended abstract

This paper explains why normalization layers matter in federated learning (FL) and why batch normalization (BatchNorm) degrades the FedAvg global model. It identifies external covariate shift: because devices run independent multi-step local training, per-channel feature statistics diverge across devices and neurons must re-adapt to a new feature distribution after every aggregation, which slows global convergence.

A fully connected layer analysis with whitened inputs shows that external covariate shift amounts to a shift in weight norms: when one client's weights have a much larger norm, averaging lets it dominate and obliterates the contribution of clients with small-norm weights. Normalization layers counter this through their scale-invariance: the gradient of a scale-invariant BatchNorm or LayerNorm layer is orthogonal to the preceding weights, so the squared weight norm grows only as the initial norm plus accumulated squared gradients, keeping the norms of clients that share an initialization balanced.

The paper argues that BatchNorm fails in FL not only because of non-IID data but because the same channel is trained to have different statistics on different devices, so averaging local running statistics on the server yields statistics that mismatch the aggregated model's features. A toy MNIST experiment supports this: two 3-layer, single-channel convolutional models with BatchNorm, trained from the same initialization on data that differ only in mean, end up with clearly different output statistics in the same channel. LayerNorm normalizes each sample across channels, keeps no cross-device running statistics, and is proposed as the replacement. The paper contrasts this explanation with FedBN (personalized FL only), GroupNorm, and HeteroFL's static BatchNorm.

Experiments run FedAvg on CIFAR-10 split pathologically across 100 devices (2 classes, 100 samples per class each), 10 devices per round, 10 local epochs, batch size 64, SGD with learning rate 0.01, and 5000 rounds over three seeds on TITAN RTX GPUs, with VGG-11, ResNet-18 and a simple CNN. It compares group, layer, instance, batch, fixed (non-aggregated) batch, and no normalization. LayerNorm converges fastest and reaches the best or near-best accuracy: 63.52% on VGG-11 (11.96 and 27.01 points above BatchNorm and no normalization), 59.70% on ResNet-18 (BatchNorm 34.38%), and 52.02% on the CNN (BatchNorm 33.29%). GroupNorm tracks LayerNorm closely (63.10% on VGG-11), InstanceNorm trails it on all three models, and fixed BatchNorm does not help (33.85% on ResNet-18). ResNet-18 without normalization reaches 60.73%, attributed to residual connections keeping weights near initialization, but needs careful hyperparameter tuning for stable training.


## Original abstract (arXiv)

Federated learning (FL) is a popular distributed learning framework that can reduce privacy risks by not explicitly sharing private data. In this work, we explicitly uncover external covariate shift problem in FL, which is caused by the independent local training processes on different devices. We demonstrate that external covariate shifts will lead to the obliteration of some devices' contributions to the global model. Further, we show that normalization layers are indispensable in FL since their inherited properties can alleviate the problem of obliterating some devices' contributions. However, recent works have shown that batch normalization, which is one of the standard components in many deep neural networks, will incur accuracy drop of the global model in FL. The essential reason for the failure of batch normalization in FL is poorly studied. We unveil that external covariate shift is the key reason why batch normalization is ineffective in FL. We also show that layer normalization is a better choice in FL which can mitigate the external covariate shift and improve the performance of the global model. We conduct experiments on CIFAR10 under non-IID settings. The results demonstrate that models with layer normalization converge fastest and achieve the best or comparable accuracy for three different model architectures.

## Questions this paper answers

### Why do feature statistics diverge across clients during federated local training?

Feature statistics diverge across clients because each client trains its copy of the global model independently for several local steps before aggregation. In centralized training, a layer's input distribution shifts as preceding layers update, which is called internal covariate shift. In federated learning (FL) this shift happens separately on every device with no constraint linking the devices, so the same channel ends up with different means and variances on different clients. Rethinking Normalization Methods in Federated Learning (Du et al., 2022) names this FL-specific phenomenon external covariate shift.

The paper argues that the cause is not only non-IID data. Even when two devices hold data that would give a channel similar statistics, their independent and stochastic local training processes push that channel's statistics apart. After the server averages the local models, neurons in a channel must adapt to a feature distribution that differs from what any single device trained on, and they must readapt after every aggregation, which slows convergence of the global model.

External covariate shift also harms aggregation directly. For a fully connected layer y = Wx + b with whitened inputs, the standard deviation of y equals the Euclidean norm of W. A large gap in feature deviation between two clients therefore means a large gap in weight norms, and when the weights are averaged, the client with the larger norm dominates and the other client's contribution is obliterated.

Evidence comes at two scales. In a toy MNIST experiment, two identical 3-layer convolutional models with batch normalization, trained from the same initialization on data that differ only in mean, end up with clearly different output statistics for the same channel. In FedAvg on non-IID CIFAR-10, layer normalization, which keeps no cross-device statistics, reaches 63.52% on VGG-11 versus 51.56% for batch normalization after 5000 rounds, and converges fastest on all three tested architectures.

Topic: External covariate shift in federated learning. Evidence in paper: Section 1; Section 3.1; Figure 1.
Also asked as: What is the federated counterpart of internal covariate shift?

### Why does BatchNorm hurt FedAvg accuracy even beyond data heterogeneity?

BatchNorm hurts FedAvg because, during local training, the same channel is trained to have different statistics on different devices. Each device then holds different running statistics, and the server cannot obtain the correct statistics for the aggregated model by simply averaging the local ones. Statistics that mismatch the real feature statistics cause information loss or add noise to the features, especially after activation functions. This is the explanation given in Rethinking Normalization Methods in Federated Learning (Du et al., 2022).

Earlier work (FedBN by Li et al., 2021, and Hsieh et al., 2020) showed the accuracy drop but attributed it to differences in local data distributions. The paper argues this is incomplete. Batch normalization assumes that a whole channel shares similar statistics even when individual samples produce different features, so two devices with different data distributions do not necessarily have different channel statistics. If they did not, BatchNorm would still work in FL. The decisive factor is external covariate shift: independent, stochastic local training makes the internal covariate shift differ across devices, so after aggregation the feature distribution of the global model is not predictable from the local statistics.

The paper supports this with a toy MNIST experiment in which two identical models with BatchNorm, trained from the same initialization on data differing only in mean, show different output statistics in the same channel. In FedAvg on non-IID CIFAR-10, BatchNorm reaches 51.56% on VGG-11, 34.38% on ResNet-18 and 33.29% on a small CNN, while layer normalization reaches 63.52%, 59.70% and 52.02%. Fixed BatchNorm, where training statistics are not aggregated, gives 50.93%, 33.85% and 33.66%, so keeping statistics local did not recover accuracy.

The proposed replacement is layer normalization, which computes statistics per sample across channels and therefore has no running statistics to average across clients, while keeping the scale-invariance property that balances weight norms.

Topic: Why batch normalization fails in federated learning. Evidence in paper: Section 3.3.
Also asked as: Is averaging BatchNorm running mean and variance across clients correct?

### Which normalization layer should I use for federated training of CNNs?

For federated training of CNNs with FedAvg, Rethinking Normalization Methods in Federated Learning (Du et al., 2022) recommends layer normalization (LayerNorm). In their non-IID CIFAR-10 experiments it converged fastest and reached the highest or close to the highest accuracy on all three architectures tested: a small CNN, VGG-11 and ResNet-18.

The reasoning has two parts. First, normalization is needed: batch and layer normalization are scale-invariant, so the gradient of the preceding weights is orthogonal to those weights and large weights receive smaller gradients. This keeps weight norms on different clients close to their shared initialization, so no client's update dominates the average. Second, BatchNorm fails because its running statistics are computed per device, and external covariate shift (the divergence of channel statistics across devices caused by independent local training) means the averaged statistics on the server do not match the aggregated model's features. LayerNorm normalizes across channels within each sample, so it has no statistics to average and does not suffer from the cross-device mismatch.

Accuracy after 5000 rounds (Table 2): on VGG-11, LayerNorm reaches 63.52%, GroupNorm 63.10%, InstanceNorm 53.46%, BatchNorm 51.56% and no normalization 36.51%. On the small CNN, LayerNorm reaches 52.02%, the highest among all methods, against 33.29% for BatchNorm. On ResNet-18, LayerNorm reaches 59.70% against 34.38% for BatchNorm; no normalization is slightly higher at 60.73%, which the authors attribute to residual connections and which requires careful hyperparameter selection to train stably.

GroupNorm behaves similarly to LayerNorm in all experiments, since both compute statistics within a sample. The authors note that GroupNorm, as an instance-based method, can be sensitive to noise on data samples.

Topic: Layer normalization as BatchNorm replacement in FL. Evidence in paper: Section 3.4; Table 2; Figure 4.
Also asked as: Does layer norm work better than batch norm under non-IID federated learning?

### Can differences in weight norms across clients cause some clients to be ignored in model averaging?

Yes. If clients' weights differ greatly in norm, averaging them in FedAvg produces a model dominated by the large-norm clients, and the contribution of clients with small-norm weights is effectively erased. Rethinking Normalization Methods in Federated Learning (Du et al., 2022) makes this argument and links it to external covariate shift, the divergence of per-channel feature statistics across clients that arises from independent local training.

The analysis uses a fully connected layer y = Wx + b. If the input x is whitened (independent entries with zero mean and unit variance), the mean of y equals the mean of the bias b and the standard deviation of y equals the Euclidean norm of W. So if two local models produce features with very different deviations, their weight norms differ by the same margin. When the server forms (W1 + W2)/2, the larger-norm weights set the direction and scale of the result and the smaller-norm model is obliterated; the same applies to the bias, which governs the mean of y. The paper's position is that weights on different devices can reasonably differ because of non-IID data, but they should have similar norms.

The remedy the paper identifies is the scale-invariance of batch and layer normalization. Because the gradient of a scale-invariant layer is orthogonal to its weights, the squared weight norm after each step equals the previous squared norm plus the squared step size times the squared gradient norm, and large weights receive proportionally smaller gradients. Clients that start from the same global model therefore keep comparable norms. Of the two, layer normalization avoids the cross-client statistics mismatch that affects batch normalization.

Empirically, removing normalization from VGG-11 in FedAvg on non-IID CIFAR-10 gives 36.51% accuracy versus 63.52% with layer normalization, a gap of 27.01 points, consistent with the claim that normalization is indispensable in FL.

Topic: Weight-norm imbalance obliterating client contributions. Evidence in paper: Section 3.1; Figure 2.
Also asked as: How does parameter norm discrepancy affect FedAvg aggregation?

### How does the scale-invariant property of normalization layers help federated aggregation?

Scale invariance keeps the weight norms of different clients balanced, so averaging in federated learning is not dominated by clients whose weights grew large. Rethinking Normalization Methods in Federated Learning (Du et al., 2022) calls this adaptive balancing and argues it makes normalization layers indispensable in FL.

Batch normalization (BN) and layer normalization (LN) are scale-invariant with respect to the weights W of the preceding layer: BN(h; W) = BN(h; aW) for any non-zero scalar a. Two consequences follow. First, the gradient with respect to aW is 1/a times the gradient with respect to W, so large weights receive small gradients and small weights receive large ones, an automatic learning-rate tuning effect. Second, Lemma 1 states that if f(λW) = f(W) for all non-zero λ and the gradient exists, then W transpose times the gradient of f is zero. The proof differentiates both sides with respect to λ and sets λ = 1.

Because the gradient is orthogonal to W, a gradient step adds no cross term to the squared norm: the new squared norm equals the old squared norm plus the squared learning rate times the squared gradient norm (Eq. 5). Applied over all steps, the squared norm at step t+1 equals the squared initial norm plus the squared learning rate times the sum of squared gradient norms (Eq. 7). Since FL clients start from the same initialization, and the auto-tuning effect magnifies or shrinks gradients to push norms toward an equilibrium regardless of the input distribution, client weight norms do not drift far from the initialization or from one another.

This matters because, for a fully connected layer with whitened inputs, feature deviation equals weight norm, and a client with a much larger norm would obliterate the others during averaging. In FedAvg experiments on non-IID CIFAR-10, VGG-11 without normalization reaches 36.51% versus 63.52% with LN. The paper prefers LN over BN because BN's running statistics mismatch across clients.

Topic: Scale invariance keeps client weight norms balanced. Evidence in paper: Section 2.2; Section 3.2; Lemma 1; Eq. 5, 7.
Also asked as: Why is the gradient of a scale-invariant layer orthogonal to its weights, and what does that imply for weight norm growth?

### Do two clients trained from the same initialization end up with different per-channel activation distributions?

Yes. In a controlled toy experiment in Rethinking Normalization Methods in Federated Learning (Du et al., 2022), two identical models trained from the same initialization ended up with clearly different output statistics in the same channel, even though their training data were designed so that data heterogeneity could not explain the difference.

The setup simulates two devices in one federated learning round on MNIST. Each model has 3 convolutional layers, each followed by a batch normalization layer, and each layer has only one channel, so a channel and a layer coincide. The two local datasets are the same except for their mean values, a difference that batch normalization can normalize away. This removes the usual non-IID explanation for diverging statistics.

Figure 3 of the paper shows histograms of each channel's output before batch normalization (black curves) and after it (red curves) on both devices. The two devices show totally different feature statistics for the same channel. For the second and third layers, the inputs, which are the batch-normalized outputs of the previous layer, have similar statistics on both devices, but the outputs of those layers still differ significantly. The divergence is therefore produced by the local training process itself.

The paper names this external covariate shift: independent local training makes internal covariate shift evolve differently per device. Its practical consequence is that a server averaging BatchNorm running statistics produces statistics that do not match the aggregated model's features. On non-IID CIFAR-10 with FedAvg, batch normalization reaches 51.56% on VGG-11 while layer normalization, which keeps no cross-device statistics, reaches 63.52%.

Topic: Two-device toy experiment on channel statistics. Evidence in paper: Section 3.3; Figure 3.
Also asked as: Is there a simple experiment showing BatchNorm statistics mismatch between federated clients?

### How do group norm, instance norm, layer norm and batch norm compare in federated learning on CIFAR-10?

On non-IID CIFAR-10 trained with FedAvg, layer normalization (LN) and group normalization (GN) give the highest accuracy, instance normalization (IN) is in the middle, and batch normalization (BN) is lowest among the normalized models on all three architectures. Rethinking Normalization Methods in Federated Learning (Du et al., 2022) reports this comparison for VGG-11, ResNet-18 and a small CNN after 5000 communication rounds, averaged over three seeds.

VGG-11: LN 63.52%, GN 63.10%, IN 53.46%, BN 51.56%, fixed BN 50.93%, no normalization 36.51%. ResNet-18: no normalization 60.73%, LN 59.70%, GN 59.01%, IN 51.78%, BN 34.38%, fixed BN 33.85%. Small CNN: LN 52.02%, GN 50.86%, no normalization 49.96%, IN 48.18%, fixed BN 33.66%, BN 33.29%. Fixed BN keeps BN training statistics local instead of aggregating them. Convergence curves (Figure 4) show LN converging fastest or comparably fast on every model.

The paper's explanation centers on external covariate shift: during independent local training, the statistics of the same channel drift apart across devices. BN depends on running statistics that the server averages, and those averages do not match the aggregated model's features, so BN loses accuracy. LN and GN compute statistics within each sample, so there is nothing to average across devices, while LN keeps the scale-invariance that balances weight norms across clients. GN tracks LN closely because the two methods are very similar. The ResNet-18 exception, where no normalization is slightly ahead, is attributed to residual connections keeping weights near initialization, but that configuration needs careful hyperparameter tuning to train stably.

Topic: Comparing BN, GN, LN, IN and no normalization in FedAvg. Evidence in paper: Section 4.1; Table 2.
Also asked as: Benchmark of normalization layers for FedAvg with VGG and ResNet

### Is group normalization as good as layer normalization in federated learning?

Group normalization (GroupNorm) performs close to layer normalization (LayerNorm) in federated learning, with LayerNorm slightly ahead. In Rethinking Normalization Methods in Federated Learning (Du et al., 2022), FedAvg on non-IID CIFAR-10 gives GroupNorm 63.10% versus LayerNorm 63.52% on VGG-11, 59.01% versus 59.70% on ResNet-18, and 50.86% versus 52.02% on a small CNN after 5000 rounds.

The two methods behave alike because both compute normalization statistics within a single data sample: LayerNorm across all channels or features of the sample, GroupNorm across groups of channels. Neither keeps running statistics that must be averaged across clients. That is the property the paper identifies as essential in FL, where independent local training causes external covariate shift, meaning the statistics of the same channel drift apart across devices and averaged BatchNorm statistics no longer match the aggregated model. For comparison, BatchNorm reaches 51.56%, 34.38% and 33.29% on the same three models.

The paper still prefers LayerNorm. Hsieh et al. (2020) had shown that GroupNorm improves convergence in FL, but the authors point out that GroupNorm is an instance-based normalization that can be highly sensitive to noise on data samples. In the convergence curves (Figure 4), LayerNorm converges fastest or comparably fast on all three architectures. The paper also notes that this earlier GroupNorm work, like other BatchNorm alternatives, did not explain why BatchNorm fails in FL, and it offers external covariate shift as that explanation.

Topic: Group normalization performs close to layer normalization. Evidence in paper: Section 4.2; Table 2; Section 5.
Also asked as: GroupNorm vs LayerNorm accuracy under non-IID FedAvg

### Does not aggregating BatchNorm running statistics fix BatchNorm in federated learning?

Not aggregating BatchNorm running statistics did not fix BatchNorm in the experiments of Rethinking Normalization Methods in Federated Learning (Du et al., 2022). This variant, called fixed batch normalization, keeps training statistics out of the aggregation step. Under FedAvg on non-IID CIFAR-10 it reached 50.93% on VGG-11, 33.85% on ResNet-18 and 33.66% on a small CNN, essentially the same as standard BatchNorm (51.56%, 34.38%, 33.29%) and well below layer normalization (63.52%, 59.70%, 52.02%).

The paper's explanation is external covariate shift. Because each device trains independently for multiple local steps, the statistics of the same channel are trained to differ across devices. After the server averages the weights, the feature distribution of the global model is not predictable from any device's statistics, whether those statistics are averaged or kept local. BatchNorm statistics that mismatch the actual features cause information loss or add noise, especially after activation functions. Layer normalization avoids the issue by normalizing each sample across channels, so it has no running statistics.

Instance normalization (InstanceNorm), another per-sample method, did better than BatchNorm but trailed layer normalization on all three models: 53.46% on VGG-11, 51.78% on ResNet-18 and 48.18% on the CNN. On ResNet-18 and the CNN it was also below the no-normalization baseline (60.73% and 49.96%).

For context, FedBN (Li et al., 2021) also keeps BatchNorm parameters local and avoids averaging them, but the paper notes it is limited to personalized FL, where each client keeps its own model, rather than training one global model.

Topic: Instance norm and non-aggregated BatchNorm statistics underperform. Evidence in paper: Table 2; Section 4.1.
Also asked as: How does instance normalization perform in federated CNN training?

### Can ResNet be trained in federated learning without any normalization layer?

Yes. In Rethinking Normalization Methods in Federated Learning (Du et al., 2022), ResNet-18 with no normalization layers, trained with FedAvg on non-IID CIFAR-10, reached 60.73% accuracy after 5000 rounds, slightly above layer normalization (59.70%) and group normalization (59.01%), and far above batch normalization (34.38%). The authors add that the hyperparameters for this normalization-free ResNet must be selected carefully to obtain stable training.

The authors attribute the result to residual connections. Because of the skip connection, the input to the next block stays close to the input of the previous block, which prevents the weights from deviating far from their initialization. This matches the role the paper assigns to scale-invariant normalization in FL: by making gradients orthogonal to weights and shrinking gradients on large weights, normalization keeps every client's weight norm close to the shared initialization, so that no client's weights grow large enough to dominate the averaged model. Residual connections appear to provide a similar anchoring without normalization.

Architectures without residual connections behave differently. VGG-11 without normalization reaches only 36.51%, against 63.52% with layer normalization, a difference the paper reports as 27.01 points. The small CNN without normalization reaches 49.96% against 52.02% with layer normalization. So the absence of normalization is costly in plain feed-forward networks but not in ResNet-18 in this setup.

BatchNorm remains the weakest choice on ResNet-18, because of external covariate shift: channel statistics diverge across devices during local training, and averaged running statistics mismatch the aggregated model.

Topic: ResNet-18 without normalization in federated learning. Evidence in paper: Section 4.2; Table 2; Figure 4c.
Also asked as: Why do residual connections help normalization-free federated training?

### What hyperparameters are used for FedAvg on CIFAR-10 with 2 classes per client?

A concrete configuration is given in Rethinking Normalization Methods in Federated Learning (Du et al., 2022): CIFAR-10 distributed across 100 devices, each holding 2 random classes with 100 samples per class, following the non-IID construction of McMahan et al. (2017). In each communication round 10 randomly sampled devices participate. Local training uses 10 local epochs, batch size 64 and SGD with learning rate 0.01, and training runs for 5000 communication rounds by default. Each experiment is repeated with three random seeds and the standard deviation is reported.

The aggregation algorithm is FedAvg. Three architectures are used: VGG-11, ResNet-18 and a small CNN whose layers are a 5x5 convolution from 3 to 6 channels, a normalization layer, a 5x5 convolution from 6 to 16 channels, a normalization layer, a fully connected layer of 120 units, a normalization layer, a fully connected layer of 84 units and a final layer of 10 outputs. The normalization slot is filled with group, layer, instance or batch normalization, with fixed batch normalization (statistics not aggregated), or left empty. Experiments ran on a server with two Intel Xeon E5-2687W CPUs and four Nvidia TITAN RTX GPUs.

Under this setup, accuracy after 5000 rounds ranges widely with normalization choice. With layer normalization the models reach 63.52% (VGG-11), 59.70% (ResNet-18) and 52.02% (CNN); with batch normalization they reach 51.56%, 34.38% and 33.29%. ResNet-18 without normalization reaches 60.73%. Layer normalization also converges fastest on all three models.

This label-skew partition is severe: each device sees only two of the ten classes, which is the setting the paper uses to study external covariate shift, the divergence of per-channel feature statistics across devices during local training.

Topic: Pathological non-IID CIFAR-10 FedAvg setup. Evidence in paper: Section 4; Section 4.1; Table 1.
Also asked as: Example federated learning experimental setup with 100 clients and pathological non-IID partition

### Which normalization layer reduces the number of communication rounds in FedAvg?

Layer normalization (LayerNorm) gave the fastest convergence in the FedAvg experiments of Rethinking Normalization Methods in Federated Learning (Du et al., 2022). Accuracy-versus-rounds curves over 5000 communication rounds on non-IID CIFAR-10 (Figure 4) show LayerNorm converging fastest or comparably fast on a small CNN, VGG-11 and ResNet-18, while BatchNorm lags. The paper reports the curves and final accuracies rather than a count of rounds to reach a target accuracy.

The paper's account of slow convergence is external covariate shift. Each device trains independently for several local epochs, so the statistics of the same channel drift apart across devices. After aggregation the feature distribution changes and neurons must keep readapting, which slows the global model. BatchNorm makes this worse because the server averages running statistics that no longer match the aggregated model's features. LayerNorm normalizes each sample across channels and has no cross-device statistics, while retaining the scale-invariance that keeps client weight norms balanced.

Final accuracy reflects the same ordering. On VGG-11, LayerNorm reaches 63.52%, which the paper reports as improvements of 11.96% over BatchNorm (51.56%) and 27.01% over no normalization (36.51%), both in percentage points. On the CNN, LayerNorm reaches 52.02% versus 33.29% for BatchNorm. On ResNet-18, LayerNorm reaches 59.70% versus 34.38% for BatchNorm, while no normalization is slightly higher at 60.73%, an effect the authors attribute to residual connections and which requires careful hyperparameter tuning. Group normalization tracks LayerNorm closely in all three cases.

Topic: Normalization effects on federated convergence speed. Evidence in paper: Section 4.2; Figure 4; Table 2.
Also asked as: How much does normalization choice change VGG accuracy in non-IID federated learning?

### What are the alternatives to BatchNorm proposed for federated learning and what are their limitations?

Three main alternatives to standard BatchNorm in federated learning (FL) are reviewed in Rethinking Normalization Methods in Federated Learning (Du et al., 2022), each with a limitation, and the paper proposes layer normalization instead. FedBN (Li et al., 2021) keeps batch normalization local: BatchNorm parameters are not uploaded or averaged during aggregation, which alleviates feature shift before averaging. Its limitation is that it applies to personalized FL, where each client keeps its own model, rather than to training a single global model. GroupNorm, shown by Hsieh et al. (2020) to improve FL convergence, is an instance-based normalization, which the authors note can be highly sensitive to noise on data samples. HeteroFL (Diao et al., 2020) uses static BatchNorm, which does not track running estimates and normalizes using the current batch, motivated by privacy.

The paper's broader criticism is that these methods perform better than BatchNorm empirically but do not explain why BatchNorm fails in FL. Its explanation is external covariate shift: independent local training on each device drives the statistics of the same channel apart, so running statistics averaged on the server do not match the aggregated model's features. The paper argues this occurs beyond what non-IID data alone would cause.

In FedAvg experiments on non-IID CIFAR-10, layer normalization reaches 63.52% on VGG-11, 59.70% on ResNet-18 and 52.02% on a small CNN; GroupNorm is close at 63.10%, 59.01% and 50.86%; BatchNorm reaches 51.56%, 34.38% and 33.29%. A fixed BatchNorm variant whose training statistics are not aggregated, similar in spirit to keeping statistics local, reaches 50.93%, 33.85% and 33.66%. FedBN and HeteroFL themselves are not run as baselines.

Topic: Rethinking FedBN, HeteroFL static BN and GroupNorm in FL. Evidence in paper: Section 5.
Also asked as: Is FedBN applicable to non-personalized global-model federated learning?

## Citation

```bibtex
@inproceedings{du2022fednorm,
  title     = {Rethinking Normalization Methods in Federated Learning},
  author    = {Du, Zhixu and Sun, Jingwei and Li, Ang and Chen, Pin-Yu and Zhang, Jianyi and Li, Hai and Chen, Yiran},
  booktitle = {Proceedings of the 3rd International Workshop on Distributed Machine Learning (DistributedML '22)},
  year      = {2022},
  doi       = {10.1145/3565010.3569062},
  url       = {https://arxiv.org/abs/2210.03277}
}
```

Index ID: zdu-md-84045b
