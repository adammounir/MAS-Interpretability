# Related work

## Multi-agent debate
- Du, Li, Torralba, Tenenbaum, Mordatch. *Improving factuality and reasoning in language models through multiagent debate.* ICML 2024. https://arxiv.org/abs/2305.14325
- Chen, Saha, Bansal. *ReConcile: Round-table conference improves reasoning via consensus among diverse LLMs.* ACL 2024. https://arxiv.org/abs/2309.13007
- Liang et al. *Encouraging divergent thinking in large language models through multi-agent debate* (MAD; CommonMT experiments). EMNLP 2024. https://arxiv.org/abs/2305.19118
- Choi, Zhu, Li. *Debate or vote: Which yields better decisions in multi-agent large language models?* NeurIPS 2025. https://arxiv.org/abs/2508.17536
- Hao et al. *Not all flips are conformity: Decomposing stance convergence in multi-agent LLM debate.* arXiv:2606.00820, 2026.
- Li, Naito, Shirado. *Systematic failures in collective reasoning under distributed information in multi-agent LLMs* (HiddenBench). ICML 2026. https://arxiv.org/abs/2505.11556
- He et al. *Debating truth: Debate-driven claim verification with multiple large language model agents.* arXiv:2507.19090, 2025.
- *Tool-MAD: A multi-agent debate framework for fact verification with diverse tool augmentation and adaptive retrieval.* arXiv:2601.04742, 2026.

## Attribution and label bias for a single model
- Zhao, Wallace, Feng, Klein, Singh. *Calibrate before use: Improving few-shot performance of language models.* ICML 2021. https://arxiv.org/abs/2102.09690
- Cohen-Wang, Shah, Georgiev, Madry. *ContextCite: Attributing model generation to context.* NeurIPS 2024. Code: https://github.com/MadryLab/context-cite
- Abnar, Zuidema. *Quantifying attention flow in transformers* (attention rollout). ACL 2020. https://arxiv.org/abs/2005.00928
- Yin, Neubig. *Interpreting language models with contrastive explanations* (gradient norm, gradient x input). EMNLP 2022. https://arxiv.org/abs/2202.10419
- Shrikumar, Greenside, Shcherbina, Kundaje. *Not just a black box: Learning important features through propagating activation differences.* arXiv:1605.01713, 2016.
- Poché et al. *Interpreto: An explainability library for transformers.* arXiv:2512.09730, 2025. Code: https://github.com/FOR-sight-ai/interpreto

## Attribution and credit in multi-agent systems
- Lu, Huang, Lin, Lee. *Agents that matter.* arXiv:2605.27621, 2026 (agent-level Shapley and related values with re-execution).
- Hua et al. *Shapley-Coop: Credit assignment for emergent cooperation in self-interested LLM agents.* NeurIPS 2025 (values estimated by the LLMs).
- Zhang et al. *Which agent causes task failures and when?* (Who&When). ICML 2025 (failure attribution with LLM judges).
- Jiang, Zhu, Zhu. *Semantic cooperative games.* arXiv:2607.18255, 2026.
- Shah. *Causal agent replay.* arXiv:2606.08275, 2026 (single agent, counterfactual replay).
- Tang, Barke, Agarwal. *Tokengeist: Multi-turn attribution tracing in agentic conversations.* arXiv:2607.22610, 2026. **Closest work**: flat attribution misses sources restated by an intermediate turn ("provenance collapse"); recursive tracing, with several backends including ContextCite, recovers them. Single agent, annotated provenance; multi-agent transcripts not covered (see D-025).
- *Causal attribution for agentic decisions: Estimators, coupling, and a traceability specification.* arXiv:2609.06445, 2026 (total vs direct effect with the downstream pinned; the mediated share is not a share when paths oppose).
- *Who makes the decision? Auditing an agentic LLM pipeline for illicit cryptocurrency transaction monitoring.* arXiv:2611.29829, 2026 (causation, interventional Shapley and mediation in one pipeline).
- *Explaining the reasoning of large language models using attribution graphs* (CAGE). arXiv:2512.15663, 2025 (credit composed along paths inside one model).
- *LaunderBench: A controlled diagnostic of provenance use and handoffs in LLM research agents.* arXiv:2611.38579, 2026 (shared origin vs independent sources; tests answers, not credit).
- Gao et al. *Copies or sources? Measuring how LLM aggregators count restated evidence in multi-agent systems.* arXiv:2610.06192, 2026 (how much an aggregator weighs repetitions against independent sources). Read on 2026-12-29: **dangerous neighbour**, aggregators overcount restated evidence; it measures the belief of the aggregator, not the credit given to a source.
- Cui et al. *Efficient leave-one-out approximation in LLM multi-agent debate based on introspection* (IntrospecLOO). arXiv:2505.22192, 2025. Removes an agent but keeps the messages it influenced: the kind of credit that our test targets.
- Chen et al. *The trace is the state: Unbiased credit assignment for LLM agent teams.* arXiv:2603.06859, 2026 (credit of each message by counterfactual re-execution; abstract only read).
- Guo, Long, Zhang. *BLADE: Auditing information use for failure attribution in LLM multi-agent systems.* arXiv:2610.18780, 2026.
- Triantafyllou et al. *Agent-specific effects.* ICML 2024 (effects through other agents in multi-agent MDPs).

## Internals of agents and mechanistic interpretability
- Ni, Zou. *Silent dissent: LLM agents that yield to the majority still represent their original premise.* arXiv:2610.02702, 2026.
- Batra et al. *Who convinced whom? Tracing how LLMs change their minds in multi-agent systems.* arXiv:2610.35930, 2026.
- Hu. *One axis, no brake: Self-knowledge limits the filtering of harmful peer conformity in LLMs.* arXiv:2609.18998, 2026.
- Lasnier, Zebaze, Seddah, Bawden, Sagot. *Translation heads: Disentangling meaning from language in LLM-based machine translation.* arXiv:2602.04613, 2026.
- *How LLMs Are Persuaded: A Few Attention Heads, Rerouted.* arXiv:2605.09314, 2026. A few decision heads carry the effect of a persuasive passage, on two tasks; no peer agent, no relay.
- *Not Just RLHF: Why Alignment Alone Won't Fix Multi-Agent Sycophancy.* arXiv:2605.12991, 2026. Pressure from simulated peers, localized to a window of layers, not to heads.
- *LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know.* arXiv:2612.12830, 2026. The claim of a user, carried by a set of heads.
- Chen et al. *From yes-men to truth-tellers: Addressing sycophancy in large language models with pinpoint tuning.* ICML 2024. https://arxiv.org/abs/2409.01658
- Heimersheim, Nanda. *How to use and interpret activation patching.* arXiv:2404.15255, 2024.
- Syed, Rager, Conmy. *Attribution patching outperforms automated circuit discovery.* BlackboxNLP 2024.
- Lieberum et al. *Gemma Scope: Open sparse autoencoders everywhere all at once on Gemma 2.* BlackboxNLP 2024.

## Warnings, withdrawals and distance in the context (phase 2, P-022)
Read in part only (abstract or excerpts), to be read in full before they are cited in a paper.
- Kwon. *Reclaim Evaluation: A Lossy Memory Is Worse Than an Empty One.* arXiv:2606.25449, 2026. In one 8B model, a generic correction works better when the error is pushed back behind unrelated text: the opposite of our prediction for the distance.
- Wang. *A One-Line Warning Steers Language Models Unevenly.* SSRN 7822679, 2026. Strength of a warning placed after the text; on known facts, models check the fact and do not obey the label. Reason for our invented objects.
- Aluguvelly. *What Remains After Retraction? Evidence Withdrawal in Medical VLMs.* arXiv:2612.11284, 2026.
- Shnaidman. *Reset Is Not Recovery: Evaluating Recoverability from False Conversational Context via Sycophancy Hysteresis.* arXiv:2609.33672, 2026.
- García. *Which Number Is Sticky? What Survives Source Withdrawal in Sequential LLM Financial Analysis.* SSRN 7411618, 2026.
- *Clarification Is Not Correction: LLMs Fail to Let Go.* arXiv:2609.25337, 2026. The same information in another order.
- Ni. *Position Matters More Than Channel: Talking a Language Model Out of a Correct Answer.* arXiv:2610.34809, 2026.
- Li, Wu, Chen, Zheng. *Same Answer, Different Future: Dissociating Belief Content and Evidence Weight in Language Models.* arXiv:2611.07913, 2026.

## Data
- Yang et al. *HotpotQA: A dataset for diverse, explainable multi-hop question answering.* EMNLP 2018.
- Trivedi et al. *MuSiQue: Multihop questions via single-hop question composition.* TACL 2022.
- Thorne, Vlachos, Christodoulopoulos, Mittal. *FEVER: A large-scale dataset for fact extraction and verification.* NAACL 2018.
- He, Wang, Xiong, Liu. *The box is in the pen: Evaluating commonsense reasoning in neural machine translation* (CommonMT). Findings of EMNLP 2020.
- Geva et al. *Did Aristotle use a laptop?* (StrategyQA). TACL 2021.
- Clark et al. *BoolQ: Exploring the surprising difficulty of natural yes/no questions.* NAACL 2019.
- Nie et al. *Adversarial NLI.* ACL 2020.

## Computing
- Fix, Vialle, Hellequin, Mercier, Mercier, Tavernier. *Feedback from a data center for education at CentraleSupélec engineering school.* IPDPSW 2022. doi:10.1109/IPDPSW55747.2022.00065 (to cite for the use of the DCE).

## Causal background
- Wright. *Correlation and causation.* Journal of Agricultural Research, 1921 (path tracing).
- Pearl. *Direct and indirect effects.* UAI 2001.
- Avin, Shpitser, Pearl. *Identifiability of path-specific effects.* IJCAI 2005.
