# Code Repositories

This directory contains cloned repositories for the Hindsight-Supervised Pre-correction Preference Drift Detection research project.

---

## Repository 1: PersonaMem (v1)

- **URL**: https://github.com/bowen-upenn/PersonaMem
- **Paper**: arXiv:2504.14225 — "Know Me, Respond to Me: Benchmarking LLMs for Dynamic User Profiling"
- **Location**: `code/personamem/`
- **Purpose**: Benchmark code for PersonaMem v1 — evaluation of LLM dynamic user profiling

### Key Files
- `inference.py`: Main evaluation script for running LLMs on PersonaMem benchmark
- `inference_standalone_openai.py`: OpenAI-specific evaluation
- `prepare_data.py`: Data preparation pipeline
- `prepare_blocks.py`: Context window block preparation
- `conversation_infill.py`: Conversation generation utilities
- `config.yaml`: Configuration for models and evaluation settings

### Usage
```bash
# Prepare data
python prepare_data.py

# Run inference
python inference.py --model gpt-4 --context_length 32k
```

### Notes
- v2 dataset available on HuggingFace (`bowen-upenn/PersonaMem-v2`)
- Contains pipeline for generating personalized dialogue evaluation
- Key baseline for our pre-correction detection task

---

## Repository 2: PERMA

- **URL**: https://github.com/PolarisLiu1/PERMA
- **Paper**: arXiv:2603.23231 — "PERMA: Benchmarking Personalized Memory Agents via Event-Driven Preference"
- **Location**: `code/perma/`
- **Purpose**: Event-driven dynamic persona benchmark with temporal evaluation

### Key Files
- `code/`: Main evaluation and benchmark code
- `requirements.txt`: Python dependencies

### Notes
- Implements two-stage event-driven data generation (timeline + dialogue agent)
- Evaluates: task completion, preference consistency, information confidence
- Includes user simulator for multi-turn interactive evaluation
- Temporal probing evaluation at different interaction depths

---

## Repository 3: HorizonBench

- **URL**: https://github.com/stellalisy/HorizonBench
- **Paper**: arXiv:2604.17283 — "HorizonBench: Long-Horizon Personalization with Evolving Preferences"
- **Location**: `code/horizonbench/`
- **Purpose**: Benchmark and data generator for long-horizon preference evolution

### Key Files
- `evaluate.py`: Main evaluation script
- `scripts/`: Data generation and evaluation utilities
- `src/`: Core library code for mental state graph generation
- `pyproject.toml`: Dependencies

### Notes
- Contains mental state graph generator for creating controlled preference evolution data
- Data generator parameters: timeline length, evolution probability, staleness threshold
- Supports counterfactual generation for hard-negative distractors
- Critical for hypothesis (1)/(2): the generator can create our training corpus

---

## Repository 4: DRIFT

- **URL**: https://github.com/cacayaya/DRIFT
- **Paper**: arXiv:2510.02341 — "DRIFT: Learning from Abundant User Dissatisfaction in Real-World Preference Learning" (ICLR 2026)
- **Location**: `code/drift/`
- **Purpose**: Self-supervised preference learning from implicit user dissatisfaction signals

### Key Files
- `gen-drift.py`: Generate DRIFT training data from conversations
- `configs/`: Training configuration files
- `data/`: Data utilities

### Notes
- Key methodological inspiration for hindsight supervision
- Uses DSAT (dissatisfaction) signals as distant supervision
- Anchors training on real-world dissatisfaction and samples positives from evolving policy
- Directly analogous to our "hindsight supervision" using correction events

---

## Repository Usage for Research

| Repo | Primary Use |
|------|-------------|
| `personamem` | Evaluation framework for our pre-correction detector on PersonaMem benchmark |
| `perma` | Evaluation framework for temporal persona state tracking |
| `horizonbench` | Data generator for creating synthetic preference evolution corpora |
| `drift` | Methodological baseline; implicit signal mining code |
