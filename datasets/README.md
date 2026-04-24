# Datasets

This directory contains datasets for the Hindsight-Supervised Pre-correction Preference Drift Detection research project. Data files are NOT committed to git due to size. Follow download instructions below.

---

## Dataset 1: HorizonBench

### Overview
- **Source**: HuggingFace `stellalisy/HorizonBench`
- **Paper**: arXiv:2604.17283 — "HorizonBench: Long-Horizon Personalization with Evolving Preferences"
- **Size**: 4,245 benchmark items from 360 simulated users; 2.0 GB total
- **Format**: Parquet files (6 shards)
- **Task**: 5-option MCQ — identify assistant response aligned with user's *current* (possibly evolved) preferences
- **Splits**: test only (benchmark evaluation)
- **License**: Unknown (check HuggingFace)

### Key Statistics
| Attribute | Value |
|-----------|-------|
| Total items | 4,245 |
| Evolved preferences | 2,484 (58.5%) |
| Static preferences | 1,761 (41.5%) |
| Avg conversation length | ~4,300 turns, ~163K tokens |
| Generators | gemini-3-flash (2212), sonnet-4.5 (1052), o3 (981) |
| Top domains | writing_style, advice_delivery, analytical_approach, emotional_support |

### Columns
- `id`: Item identifier
- `generator`: Model that generated the conversation
- `user_id`: User identifier
- `conversation`: Full conversation history (long-form text)
- `correct_letter`: Correct answer choice (A-E)
- `options`: 5 response options
- `has_evolved`: Whether preference has evolved (bool)
- `preference_domain`: Category of preference being tested
- `distractor_letter`: Pre-evolution distractor option
- `preference_evolution`: Description of how preference changed

### Download Instructions
```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="stellalisy/HorizonBench",
    repo_type="dataset",
    local_dir="datasets/horizonbench",
)
```

### Loading the Dataset
```python
import pandas as pd
import os

dfs = []
for i in range(6):
    dfs.append(pd.read_parquet(f'datasets/horizonbench/benchmark/test-0000{i}-of-00006.parquet'))
df = pd.concat(dfs, ignore_index=True)
print(f"Total items: {len(df)}")
```

### Relevance to Research
- **Primary evaluation benchmark** for hypothesis (3): preference pre-correction detection
- Contains ground-truth provenance for every preference change via mental state graph
- "Belief-update failure" metric directly measures the hypothesis: models anchor on prior preference state
- 59% evolved preferences vs 41% static enables controlled experiments
- Hard-negative distractors (pre-evolution values) enable measuring temporal drift detection

---

## Dataset 2: PersonaMem-v2

### Overview
- **Source**: HuggingFace `bowen-upenn/PersonaMem-v2`
- **Paper**: arXiv:2512.06688 — "PersonaMem-v2: Towards Personalized Intelligence via Learning Implicit User Personas and Agentic Memory"
- **Size**: 5,000 benchmark items; 1.8 GB total (chat histories)
- **Format**: CSV (benchmark) + JSON (chat histories)
- **Task**: MCQ + open-ended — identify personalized response aligned with implicit user preference
- **Splits**: benchmark (5,000), train (18,000), validation (2,000)
- **License**: Unknown (check HuggingFace)

### Key Statistics
| Attribute | Value |
|-----------|-------|
| Benchmark items | 5,000 |
| Unique personas | 200 (benchmark), 1,000 (full) |
| Total preferences | 20,000+ |
| Context lengths | 32K and 128K token versions |
| Updated (evolved) | 1,047 (20.9%) |
| Static | 3,953 (79.1%) |
| Best model accuracy | 37-48% (frontier LLMs) |

### Preference Types
- `ask_to_forget` (1,048 items)
- `neutral_preferences` (858)
- `anti_stereotypical_pref` (855)
- `therapy_background` (627)
- `health_and_medical_conditions` (568)

### Columns (benchmark CSV)
- `persona_id`: Unique persona identifier
- `pref_type`: Type of preference
- `preference`: Ground-truth preference text
- `updated`: Whether preference has been updated/evolved
- `user_query`: In-situ user query
- `correct_answer`: Personalized correct response
- `incorrect_answers`: Non-personalized incorrect options
- `related_conversation_snippet`: Snippet where preference was revealed

### Download Instructions
```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="bowen-upenn/PersonaMem-v2",
    repo_type="dataset",
    local_dir="datasets/personamem_v2",
)
```

### Loading the Dataset
```python
import pandas as pd
df = pd.read_csv('datasets/personamem_v2/benchmark/text/benchmark.csv')
print(f"Total items: {len(df)}, Evolved: {df['updated'].sum()}")
```

### Relevance to Research
- **Primary evaluation benchmark** for hypothesis (3): tests implicit preference tracking
- Includes `updated` column indicating preference evolution (key for drift detection)
- Contains both explicit and implicit preference scenarios
- Multi-session realistic conversations at 32K and 128K token scales
- `ask_to_forget` preference type provides negative preference signals (relevant to implicit drift signals)

---

## Notes
- Both datasets are locally available in their respective directories
- Large data files (chat histories, parquet) are excluded from git via .gitignore
- Sample files in `*/samples/sample.json` are included in git for documentation
- See `papers/` directory for the papers describing each dataset
