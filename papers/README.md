# Downloaded Papers

All papers relevant to **Hindsight-Supervised Pre-correction Preference Drift Detection for Conversational Agents**.

---

## Primary Benchmark Papers (User-Specified)

### 1. PersonaMem-v2: Implicit Personas
- **File**: `2512.06688_personamem_v2.pdf`
- **Authors**: Bowen Jiang et al. (UPenn, MIT, UW, UCSB, Meta)
- **Year**: 2025 (Dec)
- **Source**: arXiv:2512.06688
- **Key Contribution**: SOTA personalization benchmark with 1,000 personas, 20K+ implicit preferences, 128K token contexts; RL fine-tuning (GRPO) for implicit personalization; agentic memory framework achieving 55% accuracy with 16× fewer tokens
- **Datasets**: PersonaMem-v2 (HF: bowen-upenn/PersonaMem-v2)
- **Code**: https://github.com/bowen-upenn/PersonaMem
- **Relevance**: Primary evaluation benchmark; `updated` column tracks preference evolution; implicit signal corpus for hindsight training

### 2. PERMA: Benchmarking Personalized Memory Agents
- **File**: `2603.23231_perma_benchmark.pdf`
- **Authors**: Shuochen Liu et al. (USTC, KU Leuven)
- **Year**: 2026 (Mar)
- **Source**: arXiv:2603.23231
- **Key Contribution**: Event-driven benchmark for temporal persona state evolution; 10 users × 20+ domains × 2,166 preferences × 800 events; 1.8M tokens; decoupled memory retrieval vs. generation evaluation
- **Datasets**: PERMA (GitHub: PolarisLiu1/PERMA)
- **Code**: https://github.com/PolarisLiu1/PERMA
- **Relevance**: Primary evaluation benchmark for temporal preference tracking; "EMERGENCE" and "SUPPLEMENT" event taxonomy directly maps to preference drift phases

---

## Key Related Papers (High Relevance)

### 3. HorizonBench: Long-Horizon Personalization with Evolving Preferences
- **File**: `2604.17283_horizonbench_evolving_prefs.pdf`
- **Authors**: Shuyue Stella Li et al. (UW, Meta, OpenAI, Stanford)
- **Year**: 2026 (Apr)
- **Source**: arXiv:2604.17283
- **Key Contribution**: 4,245 items from 360 users with 6-month histories (163K tokens); mental state graph with typed dependency edges; belief-update failure (over 1/3 of errors choose pre-evolution value); identifies state-tracking as primary bottleneck
- **Datasets**: HorizonBench (HF: stellalisy/HorizonBench)
- **Code**: https://github.com/stellalisy/HorizonBench
- **Relevance**: **Critical** — directly proves the research hypothesis; hard-negative distractors (pre-evolution values) model the "old attractor"; belief-update failure is exactly the problem we're solving

### 4. DRIFT: Learning from Abundant User Dissatisfaction
- **File**: `2510.02341_drift_user_dissatisfaction.pdf`
- **Authors**: Yifan Wang et al. (Purdue, WashU, Notre Dame, Nankai)
- **Year**: 2025 (Oct) | ICLR 2026
- **Source**: arXiv:2510.02341
- **Key Contribution**: Uses implicit user dissatisfaction (DSAT) signals as distant supervision for preference learning; anchors training on DSAT negatives, samples positives from evolving policy; +6-12% on WildBench/AlpacaEval
- **Datasets**: WildFeedback, UltraFeedback
- **Code**: https://github.com/cacayaya/DRIFT
- **Relevance**: Direct methodological analog to hindsight supervision; DSAT signals ≈ pre-correction signals; demonstrates that implicit signals can supervise preference learning

### 5. TSUBASA: Improving Long-Horizon Personalization via Evolving Memory
- **File**: `2604.07894_tsubasa_evolving_memory.pdf`
- **Authors**: Xinliang Frederick Zhang, Lu Wang (University of Michigan)
- **Year**: 2026 (Apr)
- **Source**: arXiv:2604.07894
- **Key Contribution**: Two-wing framework: (1) dynamic memory writing with RECONCILE action preserving preference evolution history; (2) context distillation self-learning to internalize user experiences; 50% improvement over Mem0 on LoCoMo
- **Datasets**: LoCoMo, LongMemEval
- **Relevance**: RECONCILE action (vs DELETE) is analogous to soft preference update; context distillation is similar to hindsight supervision objective

### 6. PersonaMem v1: Know Me, Respond to Me
- **File**: `2504.14225_personamem_v1_know_me.pdf`
- **Authors**: Bowen Jiang et al. (UPenn, Microsoft)
- **Year**: 2025 | COLM 2025
- **Source**: arXiv:2504.14225
- **Key Contribution**: Original PersonaMem benchmark for dynamic user profiling; multi-session evaluation with static and dynamic preference components; three evaluation questions (trait inference, preference tracking, personalized response)
- **Datasets**: PersonaMem (HF: bowen-upenn/PersonaMem)
- **Relevance**: v1 baseline; preference evolution tracking evaluation framework

---

## Memory Systems for Conversational AI

### 7. MemGPT: Towards LLMs as Operating Systems
- **File**: `2310.08560_memgpt_llms_as_os.pdf`
- **Authors**: Charles Packer et al. (UC Berkeley)
- **Year**: 2023 (Oct) | SOSP 2024
- **Source**: arXiv:2310.08560
- **Key Contribution**: Hierarchical virtual context management inspired by OS memory; paged memory with interrupt-driven context control; enables multi-session persistent memory
- **Relevance**: Foundational memory architecture; baseline for persistent memory systems in our evaluation

### 8. Memoria: A Scalable Agentic Memory Framework
- **File**: `2512.12686_memoria_kg_memory.pdf`
- **Authors**: Memoria team
- **Year**: 2025 (Dec)
- **Source**: arXiv:2512.12686
- **Key Contribution**: Weighted knowledge graph + dynamic session summarization; structured entities and relationships for user modeling
- **Relevance**: KG-based memory baseline; preference co-dependency edges ≈ hypothesis (4)

### 9. Enabling Personalized Long-term Interactions through Persistent Memory
- **File**: `2510.07925_personalized_long_term_persistent_memory.pdf`
- **Authors**: Various
- **Year**: 2025
- **Source**: arXiv:2510.07925
- **Key Contribution**: Implicit user profile generation and continuous refinement; demographic + preference + personality trait modeling
- **Relevance**: Profile update baseline for our system

### 10. User Preference Modeling via Weak Rewards from RAG
- **File**: `2603.20939_user_preference_modeling_weak_rewards.pdf`
- **Authors**: Various
- **Year**: 2026
- **Source**: arXiv:2603.20939
- **Key Contribution**: Implicit preference modeling using retrieval-augmented weak rewards
- **Relevance**: Baseline method for implicit preference signal extraction

### 11. Latent Preference Modeling for Cross-Session Personalized Tool Calling
- **File**: `2604.17886_latent_preference_cross_session.pdf`
- **Authors**: Various
- **Year**: 2026
- **Source**: arXiv:2604.17886
- **Key Contribution**: Latent preference space modeling across sessions; tool-calling personalization
- **Relevance**: Latent space preference representation — aligns with phase-transition hypothesis

---

## Evaluation Benchmarks

### 12. AlpsBench: LLM Personalization Benchmark
- **File**: `2603.26680_alpsbench_personalization.pdf`
- **Authors**: Jianfei Xiao et al.
- **Year**: 2026 (Mar)
- **Source**: arXiv:2603.26680
- **Key Contribution**: 2,500 sequences from WildChat; four task dimensions: extract, update, retrieve, utilize; finds models fail at memory updating
- **Relevance**: Real-dialogue benchmark covering preference update failures

### 13. BenchPreS: Preference Selectivity Benchmark
- **File**: `2603.16557_benchpres_preference_selectivity.pdf`
- **Authors**: Various
- **Year**: 2026
- **Source**: arXiv:2603.16557
- **Key Contribution**: Context-aware personalized preference selectivity; evaluates which preferences to apply when
- **Relevance**: Evaluation of preference prioritization (relevant to drift detection)

### 14. OP-Bench: Over-Personalization Benchmark
- **File**: `2601.13722_op_bench_over_personalization.pdf`
- **Authors**: Various
- **Year**: 2026 (Jan)
- **Source**: arXiv:2601.13722
- **Key Contribution**: Benchmarks over-personalization failure modes; when agents apply stale preferences incorrectly
- **Relevance**: Over-personalization = applying outdated preference state; directly related to our stale-attractor problem

### 15. MemoryArena: Multi-Session Agentic Tasks
- **File**: `2602.16313_memory_arena_multisession.pdf`
- **Authors**: Various
- **Year**: 2026 (Feb)
- **Source**: arXiv:2602.16313
- **Key Contribution**: Interdependent multi-session memory tasks; complex multi-hop memory evaluation
- **Relevance**: Evaluation baseline for our multi-session preference tracking

---

## Concept Drift & Temporal Modeling

### 16. DriftLens: Unsupervised Concept Drift Detection from Deep Representations
- **File**: `2406.17813_concept_drift_deep_representations.pdf`
- **Authors**: Various
- **Year**: 2024
- **Source**: arXiv:2406.17813
- **Key Contribution**: Distribution distance in embedding space for concept drift detection; DriftLens framework for unstructured data
- **Relevance**: Conceptual framework for detecting pre-transition signals in latent preference space

### 17. CORAL: Concept Drift Representation Learning for Time-series
- **File**: `2501.01480_coral_concept_drift_timeseries.pdf`
- **Authors**: Various
- **Year**: 2025
- **Source**: arXiv:2501.01480
- **Key Contribution**: Models time series as evolving ecosystem; self-supervised contrastive learning for drift representation
- **Relevance**: Temporal drift detection methodology applicable to preference signal sequences

---

## Surveys

### 18. A Survey of Personalized Large Language Models
- **File**: `2502.11528_survey_personalized_llm.pdf`
- **Authors**: Various
- **Year**: 2025 (Feb)
- **Source**: arXiv:2502.11528
- **Key Contribution**: Comprehensive survey of personalized LLM approaches; memory, adaptation, evaluation
- **Relevance**: Background and related work context

---

## Long-Term Conversation Benchmarks

### 19. LoCoMo: Evaluating Very Long-Term Conversational Memory
- **File**: `2402.17753_locomo_v2_evaluating_long_term.pdf`
- **Authors**: Adyasha Maharana et al. (Snap Research)
- **Year**: 2024 | ACL 2024
- **Source**: arXiv:2402.17753
- **Key Contribution**: 300-turn, 9K-token long-term dialogue benchmark; QA, event summarization, multimodal dialog; LLMs still 56% below human
- **Relevance**: Standard evaluation benchmark used by TSUBASA and others

### 20. LongMemEval: Evaluating Long-Term Memory for Agents
- **File**: `2410.10813_longmemeval.pdf`
- **Authors**: Various
- **Year**: 2024 | ICLR 2025
- **Source**: arXiv:2410.10813
- **Key Contribution**: Long-term memory evaluation for agents across chat sessions
- **Relevance**: Standard evaluation benchmark

### 21. Realistic Personalization: Long-Horizon Preference Following
- **File**: `2603.04191_realistic_personalization_long_horizon.pdf`
- **Authors**: Various
- **Year**: 2026
- **Source**: arXiv:2603.04191
- **Key Contribution**: Evaluation of long-horizon preference following in real user-LLM interactions
- **Relevance**: Evaluation protocol for our approach

---

## Foundational Papers

### 22. Attention Is All You Need
- **File**: `1706.03762_attention_is_all_you_need.pdf`
- **Authors**: Ashish Vaswani et al. (Google Brain)
- **Year**: 2017 | NeurIPS 2017
- **Source**: arXiv:1706.03762
- **Key Contribution**: Transformer architecture with multi-head self-attention
- **Relevance**: Foundation of all LLM-based approaches in this research

---

## Additional Supporting Papers

| File | ArXiv | Key Point |
|------|-------|-----------|
| `2603.20939_user_preference_modeling_weak_rewards.pdf` | 2603.20939 | Implicit preference modeling via weak rewards |
| `2604.16839_hela_mem_hebbian_learning.pdf` | 2604.16839 | Hebbian associative memory for LLM agents |
| `2504.19413_mem0_memory_system.pdf` | 2504.19413 | Mem0 production memory system (baseline) |
| `2408.00723_wildfeedback.pdf` | 2408.00723 | WildFeedback dataset used by DRIFT |
| `2504.01945_survey_mem_llm_agents.pdf` | 2504.01945 | Survey of memory for LLM agents |
| `2504.17927_memo_agent_memory.pdf` | 2504.17927 | Memory agent framework |
| `2510.23730_long_context_qa_memory.pdf` | 2510.23730 | Long-context QA memory evaluation |
| `2310.09104_locomo_long_conversation.pdf` | 2310.09104 | LoCoMo original dataset paper |
