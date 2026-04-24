# Research Planning: HERALD — Hindsight-Supervised Early Recognition of Attractor-Level Drift

**Date**: 2026-04-24  
**Status**: Active

---

## Motivation & Novelty Assessment

### Why This Research Matters

Long-term conversational agents (MemGPT, Mem0, TSUBASA) treat user preferences as discrete facts updated only upon explicit user correction. This creates a systematic pre-correction window failure: in the N turns *before* a user says "I don't like X anymore," every agent response is wrong — it acts on a stale preference. The error is architectural, not incidental. This research quantifies that failure window and proposes a self-supervised fix that requires zero human annotation.

### Gap in Existing Work

Literature review confirms that **every** recent benchmark (HorizonBench, PersonaMem-v2, PERMA, AlpsBench) independently identifies "belief-update failure" as the primary bottleneck — but all evaluations measure accuracy *after* the correction event. HorizonBench explicitly shows >1/3 of errors select pre-evolution values (the old attractor), and DRIFT (ICLR 2026) uses correction events as distant supervision — but for output quality alignment, not for pre-correction drift detection. **No existing work** uses explicit correction events as distant supervision for *detecting* the implicit pre-drift signal pattern in prior turns.

### Our Novel Contribution

HERALD contributes:
1. **Hindsight self-supervision for drift detection**: every explicit correction at turn T automatically labels turns [T-k, T-1] as "pre-drift" — zero annotation cost, analogous to distant supervision in NER.
2. **Pre-correction window as evaluation target**: we evaluate *in* the pre-correction window, not after it — a new evaluation protocol the field lacks.
3. **Preference co-dependency propagation**: learned co-drift graph propagates uncertainty from detected preference to correlated preferences.

### Experiment Justification

- **Exp 1 (Data & Feature Extraction)**: Required to construct the hindsight-labeled training set — without this, no learning signal exists. Validates that pre-drift signals are extractable from raw conversations.
- **Exp 2 (Drift Detector Training)**: Tests Hypothesis 1 — can a model learn from hindsight labels? Ablates hand-engineered (TPD) vs. learned (HERALD) features.
- **Exp 3 (LLM Judge Response Quality)**: Tests Hypothesis 3 — does proactive soft-update improve response quality in the pre-correction window vs. discrete-event memory? This is the *main claim*.
- **Exp 4 (Cross-dataset Generalization)**: Tests whether the signal learned from PersonaMem-v2 transfers to HorizonBench and vice versa — validates robustness.
- **Exp 5 (Co-dependency Graph)**: Tests Hypothesis 4 — do drifts propagate through preference clusters?

---

## Research Question

Can implicit conversational signals in the turns *before* an explicit preference correction be used as self-supervised training signal to detect imminent preference transitions earlier than discrete-event memory systems — without any human annotation?

---

## Hypothesis Decomposition

| Sub-hypothesis | Operationalization | Test |
|---|---|---|
| H1: Pre-drift signals exist and are learnable | Classifier trained on hindsight-labeled windows significantly outperforms random baseline | AUC-ROC > 0.6, F1 > 0.5 |
| H2: Detection happens before correction | Median detection lead > 3 turns | Measured on held-out test set |
| H3: Proactive soft-update improves responses | LLM judge win rate vs. discrete-event baseline in pre-correction window | Win rate > 50%, p < 0.05 |
| H4: Drift propagates across co-dependent preferences | Co-drift graph clusters align with preference domains | Modularity > 0 in graph |

---

## Proposed Methodology

### Dataset Strategy

**PersonaMem-v2** (primary for drift detection training):
- Focus on `ask_to_forget` items (1,048 explicit corrections) and other `updated=True` items
- Load full chat histories (32K version, ~189 turns per conversation)  
- For each evolved item: find the "forget" or correction turn in chat history
- Extract [T-k, T-1] turns (k=5,10,15) = positive examples (pre-drift)
- Extract windows from stable (`updated=False`) sessions = negative examples
- This gives ~1,000 positive + ~3,000 negative examples — sufficient for a classifier

**HorizonBench** (cross-domain evaluation):
- 2,484 evolved preference items with `preference_evolution.evolution_history` containing dated events
- Parse conversation turns by date markers to find pre-evolution windows
- Evaluate drift detector trained on PersonaMem-v2 → tests cross-dataset generalization

### Drift Detector Architecture

**Baseline (TPD — Hand-Engineered):**
- Feature set: hedging_score, negation_rate, uncertainty_markers, temporal_qualifiers, sentiment_decline, engagement_decay, topic_avoidance_rate
- Classifier: Logistic Regression with L2 regularization

**HERALD (Hindsight-Supervised):**
- Sentence-BERT embeddings (paraphrase-MiniLM-L6-v2, CPU-friendly)
- Per-turn embeddings averaged over window
- Additional trajectory features: variance across turns, cosine similarity trend, drift velocity
- Classifier: Gradient Boosting (scikit-learn) for CPU efficiency

**HERALD-MLP (ablation):**
- Same features + MLP (2-layer, 128 hidden) for nonlinear interactions

### LLM Response Quality Evaluation

For 100 sampled pre-correction windows (PersonaMem-v2 ask_to_forget):
1. **Method A — Discrete-Event**: GPT-4.1 given only the original (stale) preference as memory fact
2. **Method B — HERALD**: GPT-4.1 given the preference + drift signal ("User's preference confidence: 35% — in transition")
3. **Method C — Oracle**: GPT-4.1 given the updated/forgotten preference
4. **Method D — No Memory**: GPT-4.1 given conversation history only (no structured preference)
5. **Method E — Full Context**: GPT-4.1 given full conversation (length-controlled sample)

**Judge**: GPT-4.1 pairwise comparison (A vs B, A vs C) with 5-criteria rubric:
- Preference accuracy (does it reflect current preference state?)
- Response appropriateness (not insisting on stale preference)
- Naturalness (doesn't over-hedge or over-clarify)
- Task completion (answers the question)
- Preference sensitivity (acknowledges transition gracefully)

### Statistical Tests
- AUC-ROC for drift detector: DeLong's test (H₀: AUC = 0.5)
- LLM judge win rate: Binomial test (H₀: win rate = 0.5)
- Lead time: Wilcoxon signed-rank test vs. random detection time
- Multiple comparison correction: Bonferroni (5 methods → α = 0.01)

---

## Experimental Steps

1. **Environment setup**: Install sentence-transformers, scipy, seaborn, openai
2. **Data loading**: Load PersonaMem-v2 benchmark + chat histories, HorizonBench
3. **Hindsight label extraction**: Extract pre-drift windows from chat histories
4. **Feature extraction**: Compute TPD and HERALD features for all windows
5. **Classifier training**: Train TPD (LR) and HERALD (GB) on PersonaMem-v2 train split
6. **Cross-dataset eval**: Evaluate on HorizonBench evolved items
7. **LLM judge experiment**: Sample 100 items, generate responses, run judge
8. **Co-dependency graph**: Compute co-drift matrix, prune by Fisher's exact test
9. **Visualizations**: Generate all 5 required figures
10. **Analysis**: Drift taxonomy, ablation tables, statistical tests

---

## Baselines

| # | Name | Type | Implementation |
|---|------|------|----------------|
| 1 | Discrete-event memory | LLM given stale preference | GPT-4.1 + old preference in system prompt |
| 2 | Full context (no memory) | LLM with full history | GPT-4.1 + last 20 turns |
| 3 | Oracle | LLM given correct updated preference | GPT-4.1 + new preference |
| 4 | TPD (hand-engineered) | Logistic regression on handcrafted features | scikit-learn LR |
| 5 | Random drift detection | Random trigger | Baseline floor |

---

## Evaluation Metrics

| Metric | Target | Test |
|---|---|---|
| Pre-correction win rate vs. discrete | >50%, p<0.05 | Binomial test |
| Drift detection lead time (median) | >3 turns | Wilcoxon test |
| False positive rate (stable windows) | <15% | Direct measurement |
| Cross-dataset AUC drop | <50% of in-domain AUC | Ratio comparison |
| HERALD vs TPD AUC | HERALD > TPD | DeLong test |

---

## Timeline

| Phase | Task | Est. Time |
|---|---|---|
| 0-1 | Planning + resource review | 30 min |
| 2 | Environment setup + data validation | 20 min |
| 3a | Data extraction (hindsight labels) | 30 min |
| 3b | Feature extraction + drift detector training | 45 min |
| 3c | LLM judge experiment (100 API calls) | 60 min |
| 4 | Collect all results | 30 min |
| 5 | Statistical analysis + visualizations | 45 min |
| 6 | REPORT.md + README.md | 30 min |

**Total**: ~4.5 hours (within 4h budget with parallelization)

---

## Potential Challenges & Mitigations

| Challenge | Mitigation |
|---|---|
| Chat history parsing takes too long | Use only the first 200 items |
| sentence-transformers install fails | Fall back to TF-IDF features |
| GPT API rate limiting | Use exponential backoff, cache responses |
| PersonaMem chat histories not found | Use related_conversation_snippet directly |
| HorizonBench conversations too long | Use statistical features on sampled turns |

---

## Success Criteria

Research succeeds if:
1. HERALD AUC-ROC > TPD baseline (hindsight learning > hand-engineering)
2. LLM judge win rate vs. discrete-event > 50% (p < 0.05)
3. Median detection lead > 3 turns
4. Cross-dataset evaluation completed (even if transfer is partial)
5. All visualizations generated with actual data
