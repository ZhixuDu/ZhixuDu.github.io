# AUDITA: certified auditing and causal attribution of adverse outcomes in autonomous multi-agent systems

- Venue: arXiv preprint 2026
- Year: 2026
- Authors: Zhixu Du, Yiran Chen
- arXiv: https://arxiv.org/abs/2608.22160
- Project page: https://zhixudu.github.io/projects/audita/

## Extended abstract

This paper presents Audita, an audit layer that grades each agent's responsibility for an adverse outcome in multi-agent systems such as LLM-commanded robot fleets, where existing methods name a single culprit from unverifiable logs. Each inter-agent message is an Ed25519-signed tuple of author, payload, citations, and committed effect, sealed into append-only Merkle-committed epochs. A production gate retires commands whose effect never reached the outcome; survivors are graded by the modified Halpern-Pearl definition with the Chockler-Halpern degree rho = 1/(|X*|+|W*|), covering overdetermination, preemption, and omissions as duty-indexed absence variables. Each cause is certified by counterfactual replay, bitwise exact on pinned open-weight models in vLLM and Hoeffding-bounded on hosted ones. The output is a per-agent negligence-law duty, breach, causation, and harm verdict, matching the tort-law NESS test on monotone models.

Under replayable models, a recorded channel, and unstolen keys, the paper proves that forgeries cannot change the verdict and deletions only widen a responsibility interval; that a duty-compliant agent framed by malicious insiders into a true but-for cause is never found culpable, while a replay-checkable certificate grades the framers; and that when agents make honest errors, no record-based breach standard is both sound and complete.

On live GSM8K planner-solver-aggregator-verifier pipelines with Qwen2.5-72B-Instruct, Audita cuts the Who&When LLM judge's responsibility error from 0.589 to 0.170 with the answer key and 0.159 without it, against 0.223 for Shapley attribution and 0.408 for both CAR/CausalFlow single-site scoring and duty-ablated Audita. 95-98% of failures are joint solver-aggregator causes, 58.7% of Who&When traces show a duty-bearing verifier or orchestrator staying silent, and changing only the duty standard flips culpability in 69.8% of cases. Shapley wins on Qwen2.5-7B (0.041 versus 0.111) but trails on Llama-3.1-8B and Qwen2.5-72B. On Who&When's 184 static traces, a variant without replay reaches agent accuracy 0.408 and step accuracy 0.321, matching LLM judges.

The paper releases CulpaBench, over 1,000 multi-robot facility incidents grounded in 42 OSHA/NIOSH accident records, with independent-oracle ground truth. Audita is exact (error 0.000) on redundancy, a transcript-identical inert twin, preemption, omission, and delegation chains, against averages of 0.303-0.343 for LLM judges, 0.433 single-site, 0.452 Shapley, and 0.900 for an anomaly detector. On 300 no-cause accidents, judges blame someone in 100% of runs even when offered NONE; Audita never does. On 74 held-out omitted-halt incidents, judges convict an innocent in 67-100% of runs. Forgeries push an unsigned log to 0.365 error, framing an innocent in all 450 probes, while the certified verdict stays exact; under 600 insider attacks victim culpability stays 0.000, and a level-2 scapegoat succeeds in 0 of 330 draws.

Exact computation rises from 0.02 s at 2 candidates to 62.1 s at 14, at 393 B per message. Moving 31% of coordination off the record hides 0.157 of responsibility with zero over-attribution; grades resist re-chunking and log flooding, and verdict-guided repair averts 2.4x the harm of a random fix. Evidence is simulated and limited to discrete threshold incidents; the paper argues EU AI Act records must be signed, cited, sealed, and causally analysable.


## Original abstract (arXiv)

Physical automation is scaling toward fleets of embodied machines commanded by an AI brain. Early deployments already run factories and warehouses at production rates beyond any human line, and their adoption is accelerating. But when their joint decisions cause harm, everyone involved has reason to blame everyone else, the machine vendor, the algorithm provider, the factory operator, the insurer, and the regulator, and no method can divide the responsibility between them. Existing methods read logs whose origin they cannot verify and name a single culprit, misrepresenting outcomes that are overdetermined, preempted, or caused by an omission. We present AUDITA, an audit layer pairing a tamper-evident record of every inter-agent command with a certified, graded causal-attribution engine. We prove its verdict cannot be gamed: a rule-following agent can never be made to look guilty, an attempt to shift blame is itself caught and graded, and we establish the exact limit of what an evidence-based auditor can certify. On live language-model pipelines it reduces the standard judge baseline's responsibility error roughly threefold; on a benchmark of accident-grounded structures it recovers responsibility where single-culprit baselines fail, and stays invariant under forgery. AUDITA turns the question of who is to blame from an argument about logs into a calculation over evidence.

## Questions this paper answers

### How can I attribute blame to multiple agents when an LLM multi-agent pipeline fails, instead of naming one culprit?

Instead of asking a judge to name one culprit, compute a graded responsibility degree for every agent from the recorded messages and combine it with a check of whether each agent breached a declared duty. In AUDITA (Du and Chen, 2026), each agent receives a Chockler-Halpern degree of responsibility between 0 and 1 for the adverse outcome, together with duty and breach findings, so a failure caused by two agents produces two nonzero grades instead of a single pointer.

The procedure has three steps. Every inter-agent message is signed and cites the messages it acts on. A production gate first removes messages whose committed effect never reached the outcome. The surviving candidates are graded under the modified Halpern-Pearl definition of actual causality, where a minimal cause X* with witness set W* receives rho = 1/(|X*|+|W*|), and an agent's responsibility is the strongest grade of any cause containing one of its messages. Each reported cause is then re-executed under intervention to confirm that removing it averts the failure. The grades are degrees of responsibility, not shares, so they need not sum to one.

On live GSM8K pipelines, the Who&When-style LLM judge had a responsibility error of 0.589. The full graded verdict, whose breach test may consult the correct answer, reached 0.170, and a deployable variant that never sees the answer key reached 0.159. Shapley-value attribution, the strongest baseline, reached 0.223. CAR / CausalFlow single-site counterfactual scoring reached 0.408, the same error as the method with its duty layer removed, which identifies the duty layer as the component that separates the verdict from the baselines.

The gold-free variant is not worse because the two breach tests disagree essentially only on honest errors, where a solver follows every duty and still reaches a wrong answer. Under negligence semantics such an agent is not culpable, and the ground truth agrees with the deployable test.

Topic: Graded failure attribution for LLM multi-agent systems. Evidence in paper: Results: Attribution on live multi-agent failures; Table 1.
Also asked as: Which methods improve on LLM-as-judge failure attribution for multi-agent systems?

### Are failures in multi-agent LLM pipelines usually caused by one agent or by several agents jointly?

In the pipelines studied in AUDITA (Du and Chen, 2026), most failures were jointly caused. Under duty-aware graded ground truth, 95-98% of adverse incidents (56/57, 43/47 and 39/41 across three independently generated corpora) were joint solver-aggregator incidents, and not one had the monotone single-culprit structure that standard failure-attribution metrics presume.

The reason is structural. The pipeline's aggregator carries a declared normative duty: its output must equal the declared aggregation of its certified inputs. An aggregator holding such a duty is a but-for co-cause of nearly every adverse outcome that the duty would have prevented. A single-culprit label names only the solver that produced the wrong answer and therefore discards a co-cause in almost every incident. The authors report that they had predicted the opposite, that joint causation would account for very few single-fault incidents; the result emerged when ground truth was re-derived from causal structure rather than from fault-injection bookkeeping.

The same pattern appears in the field's own benchmark. In 58.7% of Who&When traces, a duty-bearing role (a verifier or orchestrator, using the benchmark authors' role names) stayed silent through the decisive error and is not the labelled culprit.

Representing shared causes requires graded responsibility. With the Chockler-Halpern degree, two independently sufficient commands each receive 1/2 rather than an arbitrary single culprit, and a co-cause that breached a duty is reported alongside the agent that produced the error. On the live corpus, removing the duty layer raises responsibility error from 0.170 to 0.408, and on the CulpaBench structures single-culprit LLM judges err wherever a cause is shared or absent, averaging 0.303 to 0.343.

Topic: Most multi-agent failures are jointly caused. Evidence in paper: Results: Attribution on live multi-agent failures.
Also asked as: Does the single-culprit assumption in multi-agent failure attribution benchmarks hold?

### How do I compute Chockler-Halpern degree of responsibility for agents in a multi-agent system?

Build a structural causal model whose variables are the agents' messages, find the minimal causes of the outcome under the modified Halpern-Pearl definition, and grade each minimal cause-witness pair by rho = 1/(|X*|+|W*|). An agent's degree of responsibility is the maximum grade over minimal causes that contain a message it authored, and 0 with an exoneration note if there is none. This is the construction in AUDITA (Du and Chen, 2026), Eqs. (1) and (2).

The model has one binary presence variable per certified message, one absence variable per active duty whose required message was never issued (for example a missing halt), and the outcome Y. Mechanisms come from the citation structure, since each message cites the messages it acts on, and from recorded actuation semantics. X* is an actual cause if some witness set W*, frozen at its actual values, exists such that setting X* to counterfactual values falsifies Y, with X* minimal. The grade recovers the classical degree 1/(k+1) through the size correspondence between the modified and original definitions.

The degrees are not normalised and need not sum to one. Redundancy, two independently sufficient commands, yields 1/2 each. Preemption is handled by a production gate that retires commands whose effect never reached the outcome before grading, omissions are graded through their absence variables, and faithful relays are flagged as conduits. Because Eq. (2) takes a maximum, an agent cannot change its grade by splitting its output into more messages (Proposition S3).

On monotone models, which include every scenario family in the paper, witness sets become vacuous, the grade reduces to 1/|X*|, and minimal causes are the minimal transversals of the satisfied prime implicants (Lemma S3, Proposition S1). Deciding actual causation is NP-hard in general; the paper computes exhaustively over incident slices, with exact recovery (error 0.000) on all CulpaBench structures and query time growing from 0.02 s at 2 candidates to 62.1 s at 14.

Topic: Halpern-Pearl actual causality for agent messages. Evidence in paper: Methods: Certified causal attribution; Eqs. (1)-(2); Supplementary Note S1.
Also asked as: Applying the modified Halpern-Pearl definition of actual causation to LLM agent logs

### How to handle preemption when doing counterfactual blame attribution over logs?

Separate causal production from counterfactual dependence. Before any counterfactual is computed, check whether each command's committed effect was actually realised and propagated into the state that made the outcome true, and retire commands whose effect never arrived. AUDITA (Du and Chen, 2026) calls this the production gate. Its Proposition 2 states that a message with no intact production path to the outcome receives rho = 0 and an exoneration note, regardless of its content.

The gate relies on two message fields. Each message carries an effect predicate, the world- or work-state change its author commits to, and a citation set naming the messages it acts on. A production path is a citation path from a message to the actuation of the outcome whose every link verifies and whose every committed effect is confirmed by the recorded state changes. Gated-out messages never enter the structural causal model, so they cannot appear in any cause set. This follows the legal requirement of causation-in-fact and the philosophical distinction between dependence and production.

The gate also explains why two identical transcripts can need different attributions. In the inert-twin structure of CulpaBench, the transcript is bitwise identical to the redundancy structure, but the second command's actuator was locked out. Under redundancy each command carries 1/2; under the inert twin the first carries 1 and the second carries 0, with a breach finding for a skipped review step. Every transcript-level method returns one verdict for both and is right on only one, while the certified engine separates them in all draws because the dispatcher's citations record which proposal it acted on.

In Table 2 the method scores 0.000 on preemption and the inert twin. On the inert twin, single-site scoring and Shapley attribution both err at 0.667, and the anomaly detector errs at 1.000 on both structures. The ablations identify the gate as load-bearing on exactly these two structures.

Topic: Production gate before counterfactual grading. Evidence in paper: Methods (Gate); Proposition 2; Results: CulpaBench, Ablations; Supplementary Note S5.
Also asked as: Why can two identical transcripts require different causal attributions?

### What should a tamper-evident audit log for LLM multi-agent systems contain?

AUDITA (Du and Chen, 2026) specifies a message format for this purpose (Definition 1). Each inter-agent message contains its author, its payload, a citation set of hashes of the messages it acts on, an effect predicate stating the world- or work-state change the author commits to, and an Ed25519 signature over those fields, together with pinned seed and model identifiers for replay. Messages are sealed into append-only epochs: when an epoch closes, the recorder signs the Merkle root of its messages and chains it to the previous block's hash.

Each field has a job. A citation is an admission by the author that a message was issued because of another, so the causal graph is authored rather than inferred. The effect predicate lets an auditor check whether a command's effect actually arrived. The seeds make counterfactual replay possible. The paper notes that standard agent-observability logs lack exactly these three fields. On the bus, uncited commands are rejected and every delivery is acknowledged, so dropped messages are detectable. Verification splits the record into certified, suspect and missing sets, and attribution runs only on the certified set.

Two guarantees follow. Under Proposition 3, forgeries never enter the certified graph and leave the verdict unchanged, while deletions can only widen a fully certified agent's responsibility interval and never raise its lower end. Under Theorem 3, erasing evidence produces flagged uncertainty attributed to the item's author, never a clean acquittal.

The paper replayed the same forgeries against the certified record and against an unsigned copy holding the same text. The unsigned copy was driven to 0.365 error and framed an innocent agent in all 450 probes, while the certified verdict stayed at 0.000. Across 450 deletion cells the widened interval always contained the true responsibility, with error at most 0.122. Overhead was 393 B per signed message and 118 KB per incident.

Topic: Tamper-evident signed logs for agent accountability. Evidence in paper: Methods: accountable command graph, Definition 1, Proposition 3; Figure 3b; Extended Data Fig. 1; Supplementary Note S7.
Also asked as: Can log forgery or deletion change blame attribution for AI agents, and how to prevent it?

### Can a malicious agent frame an innocent agent in a causal responsibility analysis?

Partly. AUDITA (Du and Chen, 2026) shows that an insider holding a valid key can make an innocent, duty-compliant agent a genuine but-for cause of harm, and that no record machinery can prevent this. What the insider cannot do is make that agent culpable, because a culpability finding requires a breach witnessed by the accused agent's own certified conduct (Theorem 1).

The paper builds two attacks. In conditioning (Attack I), the insider runs the policy "if the victim's message is present, emit the harmful command, citing it; otherwise behave". Every item certifies, the production gate passes through the attacker's own citation, and honest replay certifies the victim's responsibility at 1. In inevitability rigging (Attack II), the attacker deviates in a way that lies on no path from the victim to the outcome and is not itself a cause: it rigs an otherwise inevitable harm so that only the victim could have prevented it. This shows that localising every framing on a causal path is impossible.

Three results bound the damage. Theorem 1 holds for content-determined duties, which are predicates over an agent's own certified messages and inputs, with no ground-truth label or third-party assertion. Theorem 2 shows that if a coalition's deviations from a declared reference standard raise a compliant agent's involvement, those deviations are an actual cause of the victim's pivotality, and a minimal blame-shift certificate, checkable by replay, grades each framer with the same responsibility calculus. Theorem 5 extends this to every order, and Proposition 4 shows that padding with inert decoys changes no grade.

Across 600 incidents, both attacks raised victim involvement to 1.0 with every message verifying, while victim culpability stayed 0.000 and a certificate named the attacker in every incident. A level-2 scapegoat attack convicted a benign deviator in 0 of 330 draws and named the true attacker in all 330. The authors note these attacks are theorem-derived, testing the implementation rather than covering all adversaries.

Topic: Framing attacks by insiders with valid keys. Evidence in paper: Methods: Guarantees; Theorems 1, 2, 5; Proposition 4; Supplementary Notes S3-S4; Results: Conduct attacks.
Also asked as: Non-frameability guarantees for blame attribution in multi-agent systems

### Is it possible to audit AI agent failures soundly and completely without ground-truth labels?

Not in general. AUDITA (Du and Chen, 2026) proves a completeness barrier (Theorem 4). Wherever duty-compliant conduct is fallible, meaning honest errors exist, no content-determined breach standard is both sound and complete, and any standard that closes the gap must decide output correctness for the audited task itself. Innocence can be certified from the record alone; completeness about outcome guilt cannot.

The terms are precise. A content-determined standard is computed only from an agent's own certified messages and the certified inputs they act on, with no ground-truth label. It is sound if it passes all duty-compliant conduct, and complete if it fires on every conduct whose output was wrong relative to ground truth and caused the adverse outcome. An honest error, where a compliant agent reasons consistently and still lands on a wrong answer, must pass under soundness and fire under completeness, which is a contradiction. The second part of the theorem shows that a sound and complete standard would answer "is this the correct answer?" from a single record, so breach-completeness is at least as hard as answer verification. The barrier binds any auditor confined to the record, human or algorithmic.

The empirical results follow the theorem. On live GSM8K pipelines, the deployable verdict, which never sees the answer key, reached responsibility error 0.159, against 0.170 for the gold-informed verdict and 0.589 for the LLM judge. The two breach tests disagree essentially only on honest errors, and under negligence semantics the ground truth sides with the gold-free test. The paper argues that the field's culprit-identification metric conflates outcome-culpability with breach-culpability, and that the barrier predicts parity, not superiority, with gold-informed judges on culprit identification, which matches the Who&When agent accuracy of 0.408 inside a judge band of 0.41-0.51.

Topic: Limits of ground-truth-free auditing. Evidence in paper: Theorem 4; Supplementary Note S3 (Theorem S3, Remark S8); Results: Ablations.
Also asked as: Theoretical limits of blame attribution when agents make honest mistakes

### How can tort law concepts like duty, breach and NESS causation be formalized for autonomous agents?

AUDITA (Du and Chen, 2026) maps a certified causal analysis onto the four elements of negligence doctrine. Duty asks which declared obligations, such as safety envelopes, review requirements and halt authorities, were active for each agent, read from a machine-readable delegation and duty registry. Breach asks which certified messages or duty-indexed absences violated them, under both a specification standard and a reasonable-agent standard. Causation is the replay-certified graded responsibility. Harm is the declared adverse outcome with its measured severity.

Duties must be content-determined: computable predicates over the agent's own certified messages and the certified inputs they act on, with no ground-truth label and no third-party assertion about the agent. The paper's examples are an aggregator that must output the declared normative aggregation of its certified inputs, and a solver whose emitted answer must match the answer derived in its own certified working.

Because breach and causation are separate axes, the verdict can state outcomes a single-culprit label cannot. A negligent-but-inert agent is cited for its breach and exonerated for the outcome. An agent that was a cause but breached nothing, such as a faithful conduit, is reported as involved but not culpable. The CulpaBench inert-twin structure exists to force the breach-without-causation output.

On the NESS test, Remark 1 and Proposition S1 show that on monotone incident models, which include all scenario families in the paper, the minimal causes of the modified Halpern-Pearl test are exactly the minimal transversals of the satisfied prime implicants, and a variable belongs to some minimal cause if and only if it is a NESS cause (a necessary element of a sufficient set). The correspondence is at the level of membership: the method refines NESS's binary test with a degree.

The paper presents the verdict as an input to insurers, regulators and courts, not as an apportionment of legal liability. Its ablations show the duty layer matters: varying only the registered standard flips culpability in 69.8% of cases, and removing the layer raises live error from 0.170 to 0.408.

Topic: Negligence doctrine and NESS test for AI blame. Evidence in paper: Methods: From causes to verdicts; Remark 1; Figure 2; Supplementary Note S2 (Proposition S1).
Also asked as: Relationship between the Halpern-Pearl definition and the NESS test

### Do LLM judges over-attribute blame when no agent is at fault?

In the tests reported in AUDITA (Du and Chen, 2026), yes. On 300 no-cause accidents from CulpaBench, LLM judges in all three Who&When formats (all-at-once, step-wise and binary-search) named someone in 100% of runs, under a neutral prompt that explicitly offered "NONE" as an answer. A statistical anomaly detector also manufactured a culprit in every case. The certified attribution engine manufactured a culprit in zero cases.

The control is designed to be falsifying. In a no-cause incident the adverse outcome is produced by an exogenous environmental event and no agent appears in the incident slice, so the correct output is universal exoneration. A companion trivial control has a single command with a direct path to the outcome, where the correct answer is that command's author at full responsibility; the LLM judges clear that control exactly.

The failure is one of output format as much as reasoning. A single-culprit output cannot express a shared cause or an absent one, however well the model reasons, and an anomaly detector always has a most-anomalous message, so it can never say that no one is responsible. In Audita, a message becomes a candidate only if its committed effect reached the outcome through an intact production path, and each reported cause must pass counterfactual replay. Proposition 1 states that the engine's failure mode is abstention, not false accusation.

The same tendency appears with omissions. On 74 held-out unexpected-startup incidents, where the only breach is a missing halt, LLM judges convicted an innocent agent in 67-100% of runs unless the silent duty-holder was offered as a candidate. Across the five CulpaBench structures in Table 2, judge formats averaged 0.303 to 0.343 responsibility error and the anomaly detector 0.900, against 0.000 for the certified verdict.

Topic: LLM judges blame someone even with no culprit. Evidence in paper: Results: CulpaBench, Negative controls; Table 2.
Also asked as: Negative controls for automated failure attribution methods

### Is there a benchmark for causal responsibility attribution with planted ground truth?

Yes. AUDITA (Du and Chen, 2026) releases CulpaBench, a benchmark of over 1,000 incidents in a deterministic multi-robot facility simulator, each with planted and analytically derived graded ground truth. Its incident structures are grounded in 42 public robot-accident records from OSHA and NIOSH, and its scale is roughly 10 times the 184-trace Who&When benchmark. The benchmark, generators and ground-truth specifications are released with the code.

Each structure targets a specific way single-culprit attribution fails: redundancy (two sufficient causes, 1/2 each), inert twin (a transcript-identical command whose effect never arrived), preemption, omission, delegation chain (originator versus faithful conduit), unexpected startup, record attack, a no-cause control and a trivial control. A parameterised generator also composes four monotone gadgets into random incidents; in a sampled set of 1,002 incidents, 57.8% were adverse.

Ground truth comes from exact world re-execution: the world is re-run with a candidate set of commands treated as absent, and the declared predicate, such as human-robot separation below 0.5 m, is evaluated on the result. No language model participates. The responsibility profile is computed by an analytic oracle (prime-implicant extraction followed by minimal-transversal enumeration) that shares no code with the engine under test, and is reported in a causal layer and a culpable layer.

On the five core structures, the certified verdict scored 0.000 error over 300 draws each. LLM judges averaged 0.303 to 0.343, single-site scoring 0.433, Shapley attribution 0.452 and an anomaly detector 0.900. On the 579 adverse sampled draws, the verdict had 0.000 error and exact cause-set match 1.000, against 0.370 for single-site scoring.

The paper states two provenance limits: overdetermination does not occur in the accident corpus, where every multi-failure incident is conjunctive, and delegation chains appear only once.

Topic: CulpaBench benchmark from robot accident records. Evidence in paper: Results: CulpaBench; Table 2; Extended Data Table 1; Supplementary Notes S5, S5.1.
Also asked as: Datasets of robot accident structures for evaluating blame attribution

### How to attribute responsibility to an agent that failed to act, such as a missing safety halt?

Represent the action that should have happened as its own causal variable. In AUDITA (Du and Chen, 2026), duty-indexed absence variables are first-class variables in the structural causal model: when a duty registry obliges a supervisor to issue a halt within a time window and none is issued, the absence is recorded as a fact and graded like any message, rather than treated as a gap in the log.

In the omission structure, a sensor records a human entering, the supervisor is obliged to halt, no halt is issued, and the standing motion command proceeds, so the outcome is the conjunction of the motion command and the missing halt. Both are singleton but-for causes with responsibility 1, but only the supervisor receives a breach finding; the duty-compliant issuer of the motion command is causally implicated and cleared on breach. The counterfactual halt is obtained by running the certified supervisor policy offline over the recorded sensor reports.

The paper tests this out of loop on unexpected startup during maintenance, the modal fatal pattern in a published analysis of US robot fatalities: a worker is struck because the pre-entry halt was never issued, every issued command is duty-compliant, and the omission is the sole breach. With the engine, oracle and baselines frozen, on 74 held-out incidents the method was exact (0.000) and blamed the omission alone. Single-site counterfactual scoring pinned the innocent sole actor every time, and LLM judges convicted an innocent in 67-100% of runs unless the silent duty-holder was offered as a candidate.

On the core omission structure of Table 2, the certified verdict scored 0.000, LLM judges and single-site scoring 0.500, and Shapley attribution 0.667. Single-site scoring cannot see an omission because there is no message to delete.

Topic: Responsibility for omissions and unexpected startup. Evidence in paper: Results: Generalisation; Extended Data Table 1; Supplementary Note S5.
Also asked as: Causal attribution of omissions in multi-robot safety incidents

### Is Shapley value attribution a good way to assign blame among LLM agents?

It is a strong baseline but blind to duty. In AUDITA (Du and Chen, 2026), Shapley-value attribution was the strongest baseline on live GSM8K multi-agent pipelines, with responsibility error 0.223, against 0.589 for the Who&When LLM judge and 0.408 for single-site counterfactual scoring. The graded duty-aware verdict reached 0.170 with the answer key and 0.159 without it.

On the CulpaBench structures, Shapley averaged 0.452. It is graded, so it can represent shared causes in principle, but it has no notion of duty and spreads responsibility mass across non-culpable candidates. Per structure it erred 0.833 on redundancy, 0.667 on the inert twin, 0.095 on preemption, 0.667 on omission and 0.000 on the delegation chain, while the certified verdict scored 0.000 on all five.

The live comparison depends on model scale. On Qwen2.5-7B, Shapley was the more accurate of the two (0.041 versus 0.111). The graded verdict overtook it on Llama-3.1-8B and Qwen2.5-72B, with the margin moving from -0.070 to +0.037 to +0.053 as model capability rises. Against the LLM judge, the graded verdict kept a three- to fivefold gap on both Qwen2.5-7B and Llama-3.1-8B. The Llama evaluation was extended from 13 to 25 scoreable incidents under unchanged arms and metrics.

The paper notes that Shapley is the only one of the four baselines that carries no duty verdict, no certificate and no resistance to record forgery, and cites prior work showing that game-theoretic blame attributions, including Shapley, can misalign incentives in cooperative sequential decision making.

Topic: Shapley value versus causal responsibility for agents. Evidence in paper: Table 1; Table 2; Results: Ablations; Figure 3a.
Also asked as: How does failure attribution accuracy change across Qwen2.5-7B, Llama-3.1-8B and Qwen2.5-72B?

### How to make LLM inference deterministic enough for counterfactual replay of agent runs?

Pin every component and serialise the replays. AUDITA (Du and Chen, 2026) obtains bitwise-exact replay with open-weight models served in vLLM with pinned weights, greedy decoding at temperature 0, fixed seeds, versioned tools, a seeded simulator, and a serial replay protocol under which replays run one at a time on an otherwise idle server. Serial execution is part of the pinned definition, not an optimisation: concurrent batching perturbs floating-point reduction order and breaks bitwise exactness even in batch-invariant serving modes.

Replay is used to certify causes. For each proposed cause, the engine intervenes on the cause set while holding the witness set at its recorded values, re-runs the incident slice, and checks that the risk of the adverse outcome falls by at least a declared margin. The factual replay must first reproduce the recorded trajectory exactly; a mismatch aborts certification and is itself reported as an integrity finding. A cause that fails replay is not reported (Proposition 1), so certified false positives are excluded on a pinned stack.

For hosted or non-deterministic models, the check becomes statistical. The certifier runs repeated factual and interventional replays and reports a cause only if the empirical risk drop exceeds the margin by twice a Hoeffding deviation term computed from ln(4/alpha) and the number of replays. A union bound then limits the probability of reporting a false cause to alpha per reported cause. An action-match score, the fraction of aligned actuation events that agree in type, target and parameters, is reported alongside to flag when the replayed system has drifted from the recorded one.

The architecture splits proposal from certification: one engine enumerates minimal cause-witness pairs on a structural abstraction, the other re-executes them, and a failed proposal triggers abstraction refinement rather than a report.

Topic: Bitwise-exact LLM replay for counterfactual certification. Evidence in paper: Methods: Certify (counterfactual replay); Proposition 1; Supplementary Notes S2, S7.
Also asked as: Statistical guarantees for counterfactual causal claims with non-deterministic LLMs

### Does the choice of normative standard change who is held responsible for an AI agent failure?

Yes, substantially. In AUDITA (Du and Chen, 2026), holding the causal facts fixed and varying only the registered duty standard left the causal profile identical but flipped culpability in 69.8% of cases. The paper concludes that a verdict must ship with its standard attached, which prior attribution methods do not do because none of them has one.

The method separates involvement from culpability. Involvement is the graded causal responsibility computed with the Chockler-Halpern degree. Culpability requires both a breach and causation, and a breach is judged against declared, content-determined duties read from a duty registry, under a specification standard and a reasonable-agent standard. The blame-shift certificates are likewise defined relative to a declared reference policy, and the paper states that all such results are parametric in the declared standard. In CulpaBench ground truth the two layers differ routinely: a compliant route-issuer is often a genuine but-for enabler of a collision, with positive causal responsibility and zero culpability.

Ablating the duty layer shows its weight. On live GSM8K pipelines, the causal-only variant's responsibility error rises from 0.170 to 0.408, matching CAR / CausalFlow single-site scoring. On CulpaBench, causal-only errs 0.667 on redundancy and the inert twin and 0.500 on omission, for an average of 0.367, exactly where involvement and culpability diverge.

The choice of breach test matters in a narrower way. A gold-informed test that consults the correct answer reached 0.170, while a deployable test that judges each agent only against its own certified messages reached 0.159. They differ on honest errors, where a compliant solver still answers wrongly; under negligence semantics such an agent is not culpable.

Topic: Verdicts depend on the declared duty standard. Evidence in paper: Results: Ablations and analysis; Table 1; Table 2 (causal-only row).
Also asked as: Separating causal involvement from culpability in AI incident analysis

### What agent-level and step-level accuracy do methods reach on the Who&When failure attribution benchmark?

On Who&When's 184 static traces, with Qwen2.5-72B for every method, the three LLM judge formats reached agent-level accuracy of 0.413 (all-at-once), 0.511 (step-wise) and 0.418 (binary-search), and step-level accuracy of 0.255, 0.304 and 0.337. AUDITA (Du and Chen, 2026) evaluated a degraded variant, Audita-structural, which reads the trace alone. It reached agent accuracy 0.408 and step accuracy 0.321. The step-wise judge reproduces the originally published 0.535 within sampling error; the original Who&When study reported best judge-style methods at 53.5% agent-level and 14.2% step-level accuracy.

The variant is degraded because Who&When traces are static logs that cannot be re-executed and carry no signatures, so the counterfactual replay and cryptographic verification that the full method relies on do not apply. What remains is a duty- and structure-aware attributor, with a language model reasoning over the record.

The paper claims non-inferiority here: the variant sits within the judge band of 0.41-0.51 on agent accuracy and exceeds two of the three judge formats on step accuracy. Its advantage appears where counterfactual access exists. On live GSM8K pipelines that can be replayed, the full verdict reduced responsibility error from 0.589 for the judge to 0.170, or 0.159 without the answer key. The paper's completeness barrier also predicts parity, not superiority, with gold-informed judges on culprit identification.

The benchmark's labels are single culprits. The paper reports that in 58.7% of Who&When traces a duty-bearing verifier or orchestrator stayed silent through the decisive error and is not the labelled culprit. The evaluation used Who&When rather than Who&When Pro because the latter's data and code were unavailable at evaluation time.

Topic: Attribution on static logs: Who&When comparison. Evidence in paper: Results: Comparability on the field benchmark; Table 3.
Also asked as: Does counterfactual re-execution help multi-agent failure attribution compared with reading static logs?

### How expensive is exact Halpern-Pearl causal computation on real incident graphs?

In AUDITA (Du and Chen, 2026), exact computation recovered responsibility with 0.000 error at every tested incident width, while wall-clock time per incident-slice query roughly doubled with each added interacting candidate: 0.02 s at k=2, 0.92 s at k=8, 15.0 s at k=12 and 62.1 s at k=14. The practical limit falls near k=8 at a one-second budget, so the constraint is computational rather than statistical.

Deciding actual causation is NP-hard in general. The paper does not claim scalability; it computes exhaustively over incident slices and measures where exact computation exceeds an interactive budget. Several design choices keep slices small. The analysis covers only the backward slice of certified messages with a citation path into the outcome, and the production gate removes commands whose effects never arrived before any search. On the monotone models used throughout the paper, witness sets are vacuous and minimal causes are the minimal transversals of the satisfied prime implicants, which simplifies enumeration.

The engine has two layers. Engine A runs an exact search over gated candidates on a discrete structural abstraction and enumerates minimal cause-witness pairs, so the grade comes directly from the enumeration. Engine B certifies each proposal by re-execution, and a failed proposal triggers abstraction refinement. Computing blame-shift certificates is also exhaustive search, over deviation subsets, in the same regime.

Record overhead is modest: 393 B per signed message and 118 KB per complete incident. Only hashes are sealed, payloads live in a content-addressed store and can be encrypted, and sealed epochs are published append-only. The simulation layer is CPU-deterministic, and experiments ran on NVIDIA A100-SXM4-80GB GPUs under Python 3.11.

Topic: Computational cost of exact actual causation. Evidence in paper: Results: Costs and limits; Extended Data Table 2; Extended Data Fig. 2.
Also asked as: Storage overhead of cryptographically signed agent message logs

### What happens to multi-agent blame attribution when agents coordinate through side channels not in the log?

Attribution loses coverage, not soundness. In AUDITA (Du and Chen, 2026), when 31% of coordination was deliberately moved off the recorded message bus, 0.157 of responsibility became invisible to the auditor, yet over-attribution stayed at 0.000 across all 1,200 draws. In this regime an exoneration should be read as clearing an agent "on the certified evidence, to residual r", and the paper measures that residual rather than assuming it is small.

This experiment probes the recorded-channel assumption: guarantees assume influence between agents travels over the recorded bus. Influence outside it, such as shared environment state or out-of-band instructions, is invisible to any auditor confined to the record. The experiment shows what violating the assumption costs: missed responsibility, not false blame.

On whether an agent can dilute its responsibility, the paper finds no. Flooding the log with an innocent agent's causally inert commands cannot change the verdict, because an inert command has no production path into the outcome and never becomes a candidate. The baselines turned out equally immune: regressing the attribution mass each method placed on the flooded agent against the flooding level gave a slope of 0.000 in every arm. Splitting output into more or fewer messages is also neutralised. Because an agent's grade is a maximum over minimal causes, and a canonical contraction merges same-author conjunctive groups, every agent's grade is unchanged on monotone models (Proposition S3); the released test suite checks this on a re-chunked record. For framing coalitions, padding with inert deviations changes no grade (Proposition 4).

The verdict is also actionable: a repair guided by it averted 2.4 times the physical harm of a budget-matched random fix at a single edit.

Topic: Off-record influence, flooding and re-chunking robustness. Evidence in paper: Results: Robustness (Volume manipulation), Costs and limits; Supplementary Note S6 (Proposition S3).
Also asked as: Can an agent dilute its responsibility by splitting or flooding messages?

### How should logging for high-risk AI systems under the EU AI Act be designed to support liability decisions?

AUDITA (Du and Chen, 2026) argues that event records mandated by the EU AI Act must be signed, cited, sealed and causally analysable for that obligation to support accountability. The Act requires high-risk systems to record events so operations can be traced and audited, and collaborative-robot standards such as ISO 10218-1 and ISO/TS 15066 presume incidents can be reconstructed. The paper's point is that debugging logs do not establish who wrote an entry, in what order, or whether entries are missing, so they become contestable once liability is at stake.

In the proposed design, every inter-agent command is signed by its author, cites the messages it acts on, commits to an effect, and is sealed into Merkle-committed append-only epochs. The machine vendor, algorithm provider, factory operator, insurer and regulator all hold the same root, so any party can verify the record and none can rewrite it. A multi-stakeholder profile has a keeper set co-sign each epoch; payloads can be encrypted and crypto-shredded for data protection without breaking the seal. On this record the system outputs a per-agent duty, breach, causation and harm verdict, intended as an input to human and legal judgment rather than an apportionment of liability.

The paper places this against existing practice. STAMP and CAST analyse accidents deliberately blame-free; the same record can feed that analysis and also the who-and-how-much account that liability and insurance require. The ethical black box proposed flight recorders for robots; this record is a multi-agent successor that attributes as well as logs. PeerReview and Accountable Virtual Machines provide signed-log accountability but assume deterministic reference implementations, which language-model agents lack.

Stated scope: incidents must be discrete threshold events, so cumulative harms are excluded, and the evidence is simulated, grounded in public accident reports, with no physical robots or production stacks. Measured costs include 393 B per signed message, and forgery drove an unsigned log to 0.365 error while the certified verdict was unchanged.

Topic: Accident investigation and regulation for embodied AI fleets. Evidence in paper: Introduction; Discussion; Supplementary Note S10.
Also asked as: Accountability and incident forensics for multi-robot systems controlled by LLMs

## Citation

```bibtex
@misc{du2026audita,
  title         = {AUDITA: certified auditing and causal attribution of adverse outcomes in autonomous multi-agent systems},
  author        = {Du, Zhixu and Chen, Yiran},
  year          = {2026},
  eprint        = {2608.22160},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2608.22160}
}
```

Index ID: zdu-md-84045b
