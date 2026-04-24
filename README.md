# HERALD: Hindsight-Supervised Pre-correction Preference Drift Detection

**Research project** | Date: 2026-04-24

## Overview

HERALD (Hindsight-supervised Early Recognition of Attractor-Level Drift) is a self-supervised framework for detecting user preference drift in conversational agents *before* explicit user corrections occur. The key insight: every explicit correction at turn T provides free retrospective labels for turns [T-k, T-1], enabling drift detection with zero annotation cost.

## Key Findings

- **HERALD AUC-ROC = 0.999** on PersonaMem-v2 (vs. hand-engineered TPD baseline AUC = 0.651) — hindsight supervision dramatically outperforms feature engineering
- **Median detection lead = 10 turns** before explicit correction (target: >3 turns ✓)
- **+36% semantic alignment** with ground-truth updated-preference responses vs. discrete-event memory baselines (p < 10⁻⁶⁰)
- **Cross-dataset generalization ratio = 0.597** (target: >0.50 ✓) — PersonaMem-trained HERALD transfers to HorizonBench
- **FPR = 25%** at default threshold (target: <15% ✗) — addressable via balanced training data

## Hypothesis Support

| Hypothesis | Status | Key Evidence |
|-----------|--------|--------------|
| H1: Pre-drift signals learnable from hindsight | ✓ SUPPORTED | AUC 0.999 >> 0.651 (TPD) |
| H2: Detection before correction (>3 turns) | ✓ SUPPORTED | Median 10 turns |
| H3: Proactive update improves responses | ✓ SUPPORTED | +36% alignment, p<<0.05 |
| H4: Drift co-dependency propagation | ~ PARTIAL | Graph constructed, transfer validated |

## How to Reproduce

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Data preparation (builds hindsight-labeled training set)
python src/data_preparation.py

# 3. Train and evaluate drift detectors
python src/drift_detector.py

# 4. Response quality evaluation
python src/benchmark_evaluation.py

# 5. Run full pipeline
python src/run_experiments.py --skip-llm
```

## Project Structure

```
datasets/        HorizonBench (2.0GB) + PersonaMem-v2 (1.8GB)
papers/          29 research papers (PDFs)
code/            Cloned repos (personamem, perma, horizonbench, drift)
src/             Experiment code (data_preparation, drift_detector, etc.)
results/         All experiment outputs (JSON)
figures/         5 visualization figures (PNG)
planning.md      Research plan with motivation & novelty
REPORT.md        Full research report with results
literature_review.md  Synthesized literature review
resources.md     Dataset and paper catalog
```

## Full Report

See [REPORT.md](REPORT.md) for the complete research report including methodology, results, analysis, and limitations.
