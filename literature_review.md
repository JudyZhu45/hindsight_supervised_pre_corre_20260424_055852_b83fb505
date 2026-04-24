# Literature Review

## Hindsight-Supervised Pre-correction Preference Drift Detection for Conversational Agents

**Date**: 2026-04-24

---

## 1. Research Area Overview

This research sits at the intersection of three active research areas: (1) **long-term personalized memory for conversational agents**, (2) **implicit preference signal learning from user interactions**, and (3) **concept drift detection in streaming data**. The core hypothesis proposes that user preference change is a phase transition with detectable pre-transition signals, learnable in a self-supervised manner using explicit correction events as distant supervision.

The field has evolved rapidly in 2024–2026:
- Benchmarks have shifted from "needle-in-a-haystack" static preference retrieval → event-driven dynamic preference evolution
- Memory systems have evolved from simple RAG → structured knowledge graphs → agentic evolving memory with temporal reasoning
- Training signals have expanded beyond costly human annotations → implicit conversational feedback (DRIFT, TSUBASA)

**Key insight from the literature**: Every major recent benchmark (HorizonBench, PERMA, PersonaMem-v2, AlpsBench) independently identifies the same bottleneck — models fail not at *retrieving* stated preferences but at *updating* beliefs when preferences have evolved. This is precisely the gap our research addresses.

---

## 2. Key Papers

### 2.1 Primary Evaluation Benchmarks

#### PersonaMem-v2 (arXiv:2512.06688)
- **Authors**: Bowen Jiang et al. (UPenn, MIT, UW, UCSB, Meta, Microsoft) — Dec 2025
- **Key Contribution**: SOTA personalization benchmark with 1,000 personas, 20,000+ **implicit** preferences revealed through everyday tasks (email writing, translation, therapy), up to 128K token contexts. 5,000 benchmark Q&A + 18,000 training + 2,000 validation Q&A pairs.
- **Methodology**: Cross-scenario personalization: preferences revealed indirectly (email about Hawaiian cuisine → infers dining preference). RL fine-tuning with GRPO for personalization. Agentic memory framework: Markovian chunked memory update, capped at 2K tokens.
- **Results**: Frontier LLMs: 37–48% accuracy. Qwen3-4B with RFT: 53%. Agentic memory: 55% with 16× fewer tokens.
- **Critical finding**: "Most users still treat LLMs as tools, meaning most of their preferences are revealed only implicitly" — directly motivates studying implicit pre-correction signals.
- **Dataset available**: HuggingFace `bowen-upenn/PersonaMem-v2`

#### PERMA (arXiv:2603.23231)
- **Authors**: Shuochen Liu et al. (USTC, KU Leuven) — Mar 2026
- **Key Contribution**: Event-driven dynamic persona benchmark. Models personalization as a temporally evolving state derived from interaction events. 10 users × 20+ topics × 2,166 preferences × 800 events × 1.8M tokens. Two event types: "EMERGENCE" (new preference) and "SUPPLEMENT" (refinement of existing).
- **Methodology**: Two-stage generation: (1) timeline generation agent creates event descriptions; (2) dialogue generation agent fleshes out conversations. Three evaluation tiers: Clean, In-session Noise, Style-aligned Long-context. MCQ from three angles: task completion, preference consistency, information confidence. LLM-based user simulator for interactive multi-turn evaluation.
- **Critical finding**: Prior benchmarks "reduce the task to needle-in-a-haystack retrieval while ignoring relationships between events that drive the evolution of user preferences." PERMA explicitly tests the *process* of preference evolution, not just recall.
- **Relevance to hypothesis**: PERMA's event-driven framework operationalizes hypothesis (1) — preference pre-transition signals are learnable from the structure of events preceding explicit preference changes.

### 2.2 Evolution-Aware Personalization

#### HorizonBench (arXiv:2604.17283)
- **Authors**: Shuyue Stella Li et al. (UW, Meta, OpenAI, Stanford) — Apr 2026
- **Key Contribution**: Most rigorous benchmark for preference evolution. 4,245 items, 360 users, 6-month histories (~163K tokens), mental state graph with typed dependency edges (dietary preferences → restaurant choices → social outings). Pre-evolution values as hard-negative distractors. Three controlled experimental dimensions: evolution status, expression explicitness, context length.
- **Methodology**: State-first generator: conversations derive from mental state graph (inverts standard inference direction). Evolution probability p=0.15: life events alter 2–5 preferences simultaneously with recorded provenance. Expression tracking system separates when preferences *evolve* (state change) vs. *expressed* (surface appearance). 5-LLM consensus filter ensures history is necessary.
- **Results**: Best model (Claude-opus-4.5): 52.8%. Most score ≤20% chance baseline. Key finding: **"belief-update failure"** — over 1/3 of errors on evolved preferences select the pre-evolution value; this persists across context lengths and expression explicitness.
- **Critical finding**: "Most variance in user behavior is state-driven rather than trait-driven." State-tracking capability (not memory retrieval) is the primary bottleneck.
- **Relevance to hypothesis**: HorizonBench provides the most direct evidence that (a) preferences transition between attractor states, (b) the transition is traceable to life events with dependency propagation (hypothesis 4), and (c) models fail at belief update even when they have the information. This is exactly what our hindsight-supervised pre-correction model should fix.

#### TSUBASA (arXiv:2604.07894)
- **Authors**: Xinliang Frederick Zhang, Lu Wang (University of Michigan) — Apr 2026
- **Key Contribution**: Two-wing framework for long-horizon personalization. **Dynamic memory writing wing**: structured observation extraction + memory manager (ADD/UPDATE/RECONCILE/IGNORE actions). **Internalized memory reading wing**: teacher-student context distillation — teacher sees full context, student learns to answer with only question + memory.
- **Key design**: RECONCILE action preserves evolution history rather than destructive DELETE; temporal signals build causal narrative of preference evolution.
- **Results**: 50% improvement over Mem0; 4.9% over prior SOTA Memory-R1; 17–49% improvements on single/multi-hop QA.
- **Relevance**: RECONCILE action is analogous to our "soft preference update" (hypothesis 3). Context distillation objective is methodologically similar to our hindsight supervision: teacher (with full future context including correction) distills to student (without). The "train-inference gap" they identify is the same problem we address.

#### AlpsBench (arXiv:2603.26680)
- **Authors**: Jianfei Xiao et al. (USTC, NUS) — Mar 2026
- **Key Contribution**: 2,500 long-term real-dialogue sequences from WildChat; four lifecycle tasks: extract → update → retrieve → utilize. Key finding: models fail at *updating* memories even with strong extraction capabilities.
- **Relevance**: Confirms that preference update is the bottleneck; "handling preference drift" explicitly listed as critical challenge.

### 2.3 Implicit Signal Learning

#### DRIFT (arXiv:2510.02341) — ICLR 2026
- **Authors**: Yifan Wang et al. (Purdue, WashU, Notre Dame, Nankai) — Sep 2025
- **Key Contribution**: Dissatisfaction-Refined Iterative preFerence Training. Uses abundant implicit DSAT signals (corrections, refinements, expressed preferences in conversation) as distant supervision. DSAT signals are 12% vs SAT 5% in WildFeedback dataset (2.4× more prevalent). Anchors training on real DSAT negatives; samples positives from current policy.
- **Results**: Up to +6.23%/+7.61% WildBench, +8.95%/+12.29% AlpacaEval2 for 7B/14B models.
- **Theoretical contribution**: Proves non-vanishing preference margin and avoids gradient collapse.
- **Critical relevance**: This is the closest existing work to our hindsight supervision approach. DSAT signals ≈ pre-correction signals in our framework. The key difference: DRIFT uses DSAT for general preference *alignment* (output quality), while we use it for user *drift detection* (temporal preference tracking). DRIFT's method of using real correction events as negative labels is directly analogous to our hindsight labeling.

### 2.4 Memory Systems Relevant as Baselines

#### MemGPT (arXiv:2310.08560)
- **Key Contribution**: Hierarchical memory management (main context + external storage) with OS-inspired paging and interrupt mechanisms. Enables multi-session persistent memory.
- **Baseline role**: MemGPT/Letta represents the discrete-event memory baseline our system should outperform (hypothesis 3).

#### Memoria (arXiv:2512.12686)
- **Key Contribution**: Weighted knowledge graph + session-level summarization; structured entities/relationships for user modeling. Achieves higher accuracy + lower latency + shorter prompts than competing approaches.
- **Baseline role**: KG-based memory system; preference co-dependency edges are relevant to hypothesis (4).

#### OP-Bench (arXiv:2601.13722)
- **Key Contribution**: Benchmarks over-personalization — applying stale preferences when they should have been updated.
- **Relevance**: Over-personalization failure = anchoring on old attractor (hypothesis); our system should reduce OP-Bench failures.

---

## 3. Common Methodologies

### Memory Architectures
1. **RAG-based episodic memory**: BM25/FAISS retrieval of past conversations (MemGPT, Mem0)
2. **Structured memory with evolution**: ADD/UPDATE/DELETE/RECONCILE operations on memory store (TSUBASA, Memory-R1)
3. **Knowledge graph memory**: Weighted entities/relationships (Memoria)
4. **Parametric/agentic memory**: Compact 2K-token running summary updated via RL (PersonaMem-v2)

### Training Signals
1. **RL with verifiable rewards**: GRPO on MCQ accuracy (PersonaMem-v2)
2. **Implicit dissatisfaction signals**: DSAT detection from conversation corrections (DRIFT)
3. **Context distillation**: Teacher-student with full context (TSUBASA)
4. **Supervised from labeled preference data**: Standard supervised fine-tuning (most baselines)

### Preference Evolution Modeling
1. **Mental state graph**: Typed dependency edges with life-event provenance (HorizonBench)
2. **Event-driven dialogue**: EMERGENCE/SUPPLEMENT event taxonomy (PERMA)
3. **Markovian memory update**: Sequential chunk-by-chunk memory building (PersonaMem-v2)
4. **RECONCILE instead of DELETE**: Preserving evolution history (TSUBASA)

---

## 4. Standard Baselines

Based on the literature, our system should be compared against:

| Baseline | Paper | Type |
|----------|-------|------|
| GPT-4o / GPT-5 long-context | Multiple | LLM full-context baseline |
| Mem0 | arXiv:2504.19413 | Production memory system |
| MemGPT/Letta | arXiv:2310.08560 | Discrete-event memory baseline |
| Memory-R1 | (various) | RL memory manager |
| TSUBASA | arXiv:2604.07894 | SOTA evolving memory |
| Agentic Memory (PersonaMem-v2) | arXiv:2512.06688 | SOTA personalization memory |
| RAG (BM25/FAISS retrieval) | Standard | Retrieval baseline |
| No memory (recency window) | Standard | Naive baseline |

---

## 5. Evaluation Metrics

### Standard in the field:
- **MCQ Accuracy**: % correct on multiple-choice preference questions (PersonaMem-v2: 37-55%; HorizonBench: ≤52.8%)
- **Belief-Update Rate**: % of evolved-preference items answered correctly (HorizonBench diagnostic)
- **Pre-evolution Distractor Rate**: % of errors selecting old attractor state (HorizonBench: >1/3 of errors)
- **Turn-level F1**: F1 on QA tasks (LoCoMo, LongMemEval)
- **Token Efficiency**: Tokens consumed per accuracy gain (PersonaMem-v2: 2K vs 32K context)

### Proposed for our research:
- **Pre-transition Detection Accuracy**: % of preference drifts detected before explicit correction
- **Detection Lead (turns)**: Average number of turns before explicit correction at which drift is detected
- **False Positive Rate**: % of false drift alarms
- **Response Quality in Pre-correction Window**: BLEU/ROUGE/GPT-judge on responses in turns T-k to T-1 before correction

---

## 6. Datasets in the Literature

| Dataset | Paper | Size | Task | Downloaded |
|---------|-------|------|------|------------|
| HorizonBench | 2604.17283 | 4,245 items | Preference evolution MCQ | ✅ Yes |
| PersonaMem-v2 | 2512.06688 | 5,000 bench / 20K train | Implicit persona MCQ | ✅ Yes |
| PERMA | 2603.23231 | 800 events, 1.8M tokens | Dynamic persona state | Code available |
| PersonaMem v1 | 2504.14225 | Variable | Dynamic user profiling | Code available |
| LoCoMo | 2402.17753 | 300-turn conversations | Long-term memory QA | Code available |
| LongMemEval | 2410.10813 | Various | Agent memory evaluation | Code available |
| WildFeedback | 2408.00723 | Real-world conversations | Preference feedback | Paper downloaded |
| WildChat-1M | External | 1M conversations | Real-world conversations | Not downloaded |
| AlpsBench | 2603.26680 | 2,500 sequences | Memory lifecycle | Not downloaded |

---

## 7. Gaps and Research Opportunities

The literature reveals a clear research gap aligned with our hypothesis:

### Gap 1: Pre-transition detection (Hypothesis 1 & 2)
Every benchmark evaluates *after* the preference has been stated or evolved. None detect the **accumulating pre-transition signals** that precede an explicit correction event. HorizonBench shows models fail at belief update — but no work proactively detects drift before the explicit event occurs.

### Gap 2: Hindsight supervision without annotation (Hypothesis 1)
DRIFT uses correction events for *output quality* learning. Our hypothesis: use them as **distant supervision for detecting pre-correction patterns** in the preceding turns. No existing work applies hindsight labeling to temporal preference drift detection.

### Gap 3: Proactive soft update before explicit correction (Hypothesis 3)
All existing memory systems update on explicit triggers (stated preferences, correction events). None proactively adjust preference uncertainty based on accumulated implicit signals. TSUBASA's RECONCILE action is the closest, but still event-triggered.

### Gap 4: Preference co-dependency graph (Hypothesis 4)
HorizonBench has typed dependency edges in its mental state graph (dietary → restaurant → social plans), but this is only used for data generation, not for propagating uncertainty during inference. No existing system propagates preference drift signals through a learned co-dependency graph.

---

## 8. Recommendations for Experiment Design

### Primary Datasets
1. **HorizonBench** (4,245 items): Primary evaluation; evolved preferences with hard-negative distractors; 59% evolved
2. **PersonaMem-v2** (5,000 items): Secondary evaluation; `updated` column for drift detection; 20.9% evolved

### Proposed Training Corpus
1. Use HorizonBench data generator to create synthetic pre-correction corpora:
   - For each evolved preference item, extract turns T-k to T-1 before evolution event
   - Label: positive (pre-drift signal), negative (control pre-stable sequence)
   - This implements hypothesis (1): hindsight labeling from explicit evolution events

2. Use DRIFT methodology on WildFeedback for real-world DSAT signal extraction

### Baselines to Implement
1. **Discrete-event memory baseline**: MemGPT/Mem0 — updates only on explicit corrections
2. **Long-context LLM**: GPT-4o/Claude with full history
3. **TSUBASA** (evolving memory without pre-correction detection)
4. **Agentic memory** (PersonaMem-v2 framework)

### Evaluation Protocol
1. Compute MCQ accuracy on HorizonBench (evolved vs. static separately)
2. Measure belief-update failure rate (vs. pre-evolution distractor selection)
3. Measure PersonaMem-v2 accuracy (focus on `updated=True` items)
4. PERMA-style temporal probing evaluation at different turns before drift
5. Count "detection lead": turns before explicit correction at which our model assigns high drift probability

### Key Hyperparameters to Explore
- Pre-correction window size k (hypothesis: 5-15 turns)
- Hedging language weight in signal accumulation
- Engagement entropy threshold
- Co-dependency graph propagation strength
