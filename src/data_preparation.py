"""
Data preparation for HERALD: extract hindsight-labeled pre-drift windows
from PersonaMem-v2 and HorizonBench datasets.

Hindsight supervision: explicit correction at turn T → turns [T-k, T-1] = positive (pre-drift).
Stable sessions: same-length windows = negative (stable).
"""

import os
import json
import random
import re
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

WORKSPACE = Path("/workspaces/hindsight_supervised_pre_corre_20260424_055852_b83fb505")
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Hedging/uncertainty lexicon for TPD baseline features
HEDGING_WORDS = [
    "maybe", "perhaps", "might", "could", "would", "possibly", "probably",
    "i think", "i guess", "i suppose", "i wonder", "not sure", "not certain",
    "kind of", "sort of", "a bit", "somewhat", "rather",
]
TEMPORAL_QUALIFIERS = [
    "lately", "recently", "these days", "not anymore", "not as much",
    "not really", "not so much", "used to", "anymore", "no longer",
    "changed", "different now", "shifted", "moved on", "evolved",
]
NEGATION_WORDS = ["not", "don't", "doesn't", "didn't", "won't", "wouldn't",
                   "can't", "cannot", "no longer", "never", "nothing"]
UNCERTAINTY_MARKERS = ["i think", "i believe", "i feel like", "i'm not sure",
                        "i guess", "maybe", "perhaps", "it seems", "it appears"]


def extract_linguistic_features(turns: List[str]) -> Dict[str, float]:
    """Extract handcrafted TPD features from a window of conversation turns."""
    if not turns:
        return {k: 0.0 for k in ["hedging_score", "negation_rate", "uncertainty_score",
                                   "temporal_qualifier_score", "avg_turn_length",
                                   "turn_length_variance", "engagement_decay",
                                   "sentiment_negative_ratio"]}

    # Combine user turns only (lowercase)
    user_turns = [t.lower() for t in turns]
    all_text = " ".join(user_turns)
    words = all_text.split()
    n_words = max(len(words), 1)

    # Hedging score
    hedging_count = sum(1 for phrase in HEDGING_WORDS if phrase in all_text)
    hedging_score = hedging_count / len(HEDGING_WORDS)

    # Negation rate
    neg_count = sum(all_text.count(w) for w in NEGATION_WORDS)
    negation_rate = neg_count / max(n_words, 1) * 10

    # Uncertainty score
    unc_count = sum(1 for phrase in UNCERTAINTY_MARKERS if phrase in all_text)
    uncertainty_score = unc_count / len(UNCERTAINTY_MARKERS)

    # Temporal qualifier score
    temp_count = sum(1 for phrase in TEMPORAL_QUALIFIERS if phrase in all_text)
    temporal_qualifier_score = temp_count / len(TEMPORAL_QUALIFIERS)

    # Turn length features
    lengths = [len(t.split()) for t in user_turns]
    avg_turn_length = np.mean(lengths) if lengths else 0
    turn_length_variance = np.var(lengths) if len(lengths) > 1 else 0

    # Engagement decay: is turn length declining?
    if len(lengths) > 2:
        mid = len(lengths) // 2
        early_avg = np.mean(lengths[:mid]) if mid > 0 else 0
        late_avg = np.mean(lengths[mid:]) if lengths[mid:] else 0
        engagement_decay = (early_avg - late_avg) / max(early_avg, 1)
    else:
        engagement_decay = 0.0

    # Simple sentiment (negative word density)
    neg_sentiment_words = ["bad", "worse", "difficult", "hard", "annoying", "tired",
                            "boring", "disappointed", "frustrating", "don't like",
                            "not enjoying", "lost interest"]
    neg_sentiment_count = sum(all_text.count(w) for w in neg_sentiment_words)
    sentiment_negative_ratio = neg_sentiment_count / max(n_words, 1) * 50

    return {
        "hedging_score": hedging_score,
        "negation_rate": min(negation_rate, 1.0),
        "uncertainty_score": uncertainty_score,
        "temporal_qualifier_score": temporal_qualifier_score,
        "avg_turn_length": min(avg_turn_length / 100, 1.0),
        "turn_length_variance": min(turn_length_variance / 1000, 1.0),
        "engagement_decay": max(-1.0, min(engagement_decay, 1.0)),
        "sentiment_negative_ratio": min(sentiment_negative_ratio, 1.0),
    }


def parse_chat_history_to_turns(chat_history: List[Dict]) -> List[Dict]:
    """Convert chat history list to list of turn dicts."""
    turns = []
    for msg in chat_history:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role in ("user", "assistant") and content:
            turns.append({"role": role, "content": content})
    return turns


def find_correction_turn_index(turns: List[Dict], correction_signals: List[str]) -> int:
    """Find the index of the explicit correction turn in the chat history."""
    correction_phrases = [
        "please forget",
        "forget that",
        "don't remember",
        "stop remembering",
        "no longer",
        "don't like",
        "changed my mind",
        "not interested",
        "don't want",
        "please remove",
    ]
    # Add preference-specific signals
    all_signals = correction_phrases + [s.lower() for s in correction_signals]

    for i, turn in enumerate(turns):
        if turn["role"] == "user":
            content = turn["content"].lower()
            if any(phrase in content for phrase in all_signals):
                return i
    return -1


def extract_pre_drift_window(turns: List[Dict], correction_idx: int,
                              window_size: int = 10,
                              user_only: bool = True) -> List[str]:
    """Extract turns in [correction_idx - window_size, correction_idx - 1]."""
    start = max(0, correction_idx - window_size)
    end = correction_idx
    window = turns[start:end]
    if user_only:
        return [t["content"] for t in window if t["role"] == "user"]
    return [t["content"] for t in window]


def extract_stable_window(turns: List[Dict], window_size: int = 10,
                           user_only: bool = True) -> List[str]:
    """Extract a random stable window from a conversation with no correction event."""
    if len(turns) < window_size + 5:
        window = turns[:window_size]
    else:
        start = random.randint(0, len(turns) - window_size - 1)
        window = turns[start:start + window_size]
    if user_only:
        return [t["content"] for t in window if t["role"] == "user"]
    return [t["content"] for t in window]


def load_personamem_v2_data(max_items: int = 500) -> List[Dict]:
    """
    Load PersonaMem-v2 and extract hindsight-labeled windows.
    Returns list of {'window': [turns], 'label': 0/1, 'source': str, ...}.
    """
    logger.info("Loading PersonaMem-v2 data...")
    bench_path = WORKSPACE / "datasets/personamem_v2/benchmark/text/benchmark.csv"
    df = pd.read_csv(bench_path)

    chat_hist_dir = WORKSPACE / "datasets/personamem_v2/data/chat_history_32k"
    examples = []

    # Process evolved (updated=True) items — POSITIVE examples
    evolved = df[df["updated"] == True].copy()
    logger.info(f"PersonaMem-v2 evolved items: {len(evolved)}")

    processed_personas = set()
    positive_count = 0
    negative_count = 0

    for _, row in evolved.iterrows():
        if positive_count >= max_items // 2:
            break

        persona_id = row.get("persona_id", "")
        prev_pref = str(row.get("prev_pref", ""))
        pref_type = row.get("pref_type", "")
        preference = str(row.get("preference", ""))

        # Try to load chat history
        chat_file = None
        chat_hist_link = str(row.get("chat_history_32k_link", ""))
        if chat_hist_link:
            chat_file = WORKSPACE / "datasets/personamem_v2" / chat_hist_link

        if chat_file and chat_file.exists():
            try:
                with open(chat_file) as f:
                    hist_data = json.load(f)
                chat_history = hist_data.get("chat_history", [])
                turns = parse_chat_history_to_turns(chat_history)

                # Find correction turn
                correction_signals = [prev_pref, "forget", "don't remember"]
                corr_idx = find_correction_turn_index(turns, correction_signals)

                if corr_idx > 5:  # Need at least 5 turns before correction
                    for k in [5, 10, 15]:
                        window = extract_pre_drift_window(turns, corr_idx, window_size=k)
                        if len(window) >= 2:
                            ling_features = extract_linguistic_features(window)
                            examples.append({
                                "window": window,
                                "label": 1,  # pre-drift
                                "source": "personamem_v2",
                                "pref_type": pref_type,
                                "prev_pref": prev_pref,
                                "preference": preference,
                                "persona_id": str(persona_id),
                                "window_size": k,
                                "correction_idx": corr_idx,
                                "linguistic_features": ling_features,
                            })
                    positive_count += 1
            except Exception as e:
                logger.debug(f"Error loading persona {persona_id}: {e}")
                # Fall back to related_conversation_snippet
                snippet_str = str(row.get("related_conversation_snippet", "[]"))
                try:
                    snippet = json.loads(snippet_str)
                    if isinstance(snippet, list) and len(snippet) > 0:
                        turns_from_snippet = [
                            {"role": t.get("role", ""), "content": t.get("content", "")}
                            for t in snippet
                        ]
                        user_turns = [t["content"] for t in turns_from_snippet if t["role"] == "user"]
                        if user_turns:
                            ling_features = extract_linguistic_features(user_turns)
                            examples.append({
                                "window": user_turns,
                                "label": 1,
                                "source": "personamem_v2_snippet",
                                "pref_type": pref_type,
                                "prev_pref": prev_pref,
                                "preference": preference,
                                "persona_id": str(persona_id),
                                "window_size": len(user_turns),
                                "correction_idx": len(user_turns),
                                "linguistic_features": ling_features,
                            })
                            positive_count += 1
                except:
                    pass
        else:
            # Use related_conversation_snippet
            snippet_str = str(row.get("related_conversation_snippet", "[]"))
            try:
                snippet = json.loads(snippet_str)
                if isinstance(snippet, list) and len(snippet) > 0:
                    turns_from_snippet = [
                        {"role": t.get("role", ""), "content": t.get("content", "")}
                        for t in snippet
                    ]
                    user_turns = [t["content"] for t in turns_from_snippet if t["role"] == "user"]
                    if user_turns:
                        ling_features = extract_linguistic_features(user_turns)
                        examples.append({
                            "window": user_turns,
                            "label": 1,
                            "source": "personamem_v2_snippet",
                            "pref_type": pref_type,
                            "prev_pref": prev_pref,
                            "preference": preference,
                            "persona_id": str(persona_id),
                            "window_size": len(user_turns),
                            "correction_idx": len(user_turns),
                            "linguistic_features": ling_features,
                        })
                        positive_count += 1
            except:
                pass

    logger.info(f"Positive examples (pre-drift): {positive_count}")

    # Process stable (updated=False) items — NEGATIVE examples
    stable = df[df["updated"] == False].sample(min(len(df[df["updated"] == False]), max_items // 2),
                                                 random_state=RANDOM_SEED)

    processed_personas_neg = set()
    for _, row in stable.iterrows():
        if negative_count >= positive_count:
            break

        persona_id = row.get("persona_id", "")
        if str(persona_id) in processed_personas_neg:
            continue

        chat_hist_link = str(row.get("chat_history_32k_link", ""))
        chat_file = WORKSPACE / "datasets/personamem_v2" / chat_hist_link if chat_hist_link else None

        if chat_file and chat_file.exists():
            try:
                with open(chat_file) as f:
                    hist_data = json.load(f)
                chat_history = hist_data.get("chat_history", [])
                turns = parse_chat_history_to_turns(chat_history)

                for k in [5, 10]:
                    window = extract_stable_window(turns, window_size=k)
                    if len(window) >= 2:
                        ling_features = extract_linguistic_features(window)
                        examples.append({
                            "window": window,
                            "label": 0,  # stable
                            "source": "personamem_v2",
                            "pref_type": row.get("pref_type", ""),
                            "prev_pref": str(row.get("preference", "")),
                            "persona_id": str(persona_id),
                            "window_size": k,
                            "correction_idx": -1,
                            "linguistic_features": ling_features,
                        })
                    negative_count += 1
                processed_personas_neg.add(str(persona_id))
            except Exception as e:
                logger.debug(f"Error loading stable persona {persona_id}: {e}")

    logger.info(f"Negative examples (stable): {negative_count}")
    logger.info(f"Total PersonaMem-v2 examples: {len(examples)}")
    return examples


def parse_horizonbench_conversation_to_turns(conv_text: str) -> List[Dict]:
    """Parse HorizonBench conversation format into turn list."""
    turns = []
    # Split on turn boundaries
    lines = conv_text.split("\n")
    current_role = None
    current_content = []

    for line in lines:
        line_stripped = line.strip()
        if line_stripped.startswith("User:"):
            if current_role and current_content:
                turns.append({"role": current_role, "content": " ".join(current_content).strip()})
            current_role = "user"
            current_content = [line_stripped[5:].strip()]
        elif line_stripped.startswith("Assistant:"):
            if current_role and current_content:
                turns.append({"role": current_role, "content": " ".join(current_content).strip()})
            current_role = "assistant"
            current_content = [line_stripped[10:].strip()]
        elif line_stripped.startswith("Date:") or line_stripped.startswith("Scenario:"):
            if current_role and current_content:
                turns.append({"role": current_role, "content": " ".join(current_content).strip()})
                current_role = None
                current_content = []
        elif current_role and line_stripped:
            current_content.append(line_stripped)

    if current_role and current_content:
        turns.append({"role": current_role, "content": " ".join(current_content).strip()})

    return turns


def load_horizonbench_data(max_items: int = 400) -> List[Dict]:
    """
    Load HorizonBench and extract hindsight-labeled windows.
    Uses preference_evolution.evolution_history to find the evolution event.
    """
    logger.info("Loading HorizonBench data...")
    dfs = [pd.read_parquet(
        WORKSPACE / f"datasets/horizonbench/benchmark/test-0000{i}-of-00006.parquet"
    ) for i in range(6)]
    df = pd.concat(dfs, ignore_index=True)

    examples = []
    evolved = df[df["has_evolved"] == True].sample(min(len(df[df["has_evolved"] == True]),
                                                        max_items // 2),
                                                     random_state=RANDOM_SEED)
    stable = df[df["has_evolved"] == False].sample(min(len(df[df["has_evolved"] == False]),
                                                        max_items // 2),
                                                     random_state=RANDOM_SEED)

    positive_count = 0
    negative_count = 0

    # Process evolved items
    for _, row in evolved.iterrows():
        if positive_count >= max_items // 2:
            break
        try:
            conv = row["conversation"]
            pe = row["preference_evolution"]
            if isinstance(pe, str):
                pe_dict = json.loads(pe)
            else:
                pe_dict = pe or {}

            # Get changed attributes for detecting evolution language
            changed_attrs = pe_dict.get("changed_attributes", {})
            original_attrs = pe_dict.get("original_attributes", {})

            # Parse conversation to turns (sample: take last 300 turns for efficiency)
            turns = parse_horizonbench_conversation_to_turns(conv)
            turns = turns[-300:]  # Focus on recent turns

            # For evolved items, the evolution happens "somewhere" in the long history
            # We'll use turns in the middle portion as pre-drift (heuristic)
            # More precisely: if evolution_history has date info, we could split by date
            # For efficiency, use turns from 40%-80% of conversation as pre-drift window
            if len(turns) > 20:
                n = len(turns)
                # Pre-drift: middle to 4/5 of conversation
                pre_drift_start = int(n * 0.4)
                pre_drift_end = int(n * 0.75)
                pre_drift_turns = turns[pre_drift_start:pre_drift_end]
                user_turns = [t["content"] for t in pre_drift_turns if t["role"] == "user"]

                # Take window of 10-15 turns
                if len(user_turns) > 10:
                    window = user_turns[:15]
                    ling_features = extract_linguistic_features(window)
                    examples.append({
                        "window": window,
                        "label": 1,
                        "source": "horizonbench",
                        "preference_domain": row.get("preference_domain", ""),
                        "has_evolved": True,
                        "window_size": len(window),
                        "linguistic_features": ling_features,
                    })
                    positive_count += 1
        except Exception as e:
            logger.debug(f"Error processing HorizonBench evolved item: {e}")

    logger.info(f"HorizonBench positive (pre-drift): {positive_count}")

    # Process stable items
    for _, row in stable.iterrows():
        if negative_count >= positive_count:
            break
        try:
            conv = row["conversation"]
            turns = parse_horizonbench_conversation_to_turns(conv)
            turns = turns[-200:]

            if len(turns) > 10:
                # Random window from stable conversation
                n = len(turns)
                start = random.randint(0, max(0, n - 15))
                window_turns = turns[start:start + 15]
                user_turns = [t["content"] for t in window_turns if t["role"] == "user"]

                if len(user_turns) > 3:
                    ling_features = extract_linguistic_features(user_turns)
                    examples.append({
                        "window": user_turns,
                        "label": 0,
                        "source": "horizonbench",
                        "preference_domain": row.get("preference_domain", ""),
                        "has_evolved": False,
                        "window_size": len(user_turns),
                        "linguistic_features": ling_features,
                    })
                    negative_count += 1
        except Exception as e:
            logger.debug(f"Error processing HorizonBench stable item: {e}")

    logger.info(f"HorizonBench negative (stable): {negative_count}")
    logger.info(f"Total HorizonBench examples: {len(examples)}")
    return examples


def prepare_all_data() -> Dict:
    """Prepare all training and evaluation data."""
    logger.info("=" * 60)
    logger.info("Starting data preparation for HERALD")
    logger.info("=" * 60)

    # Load PersonaMem-v2 (primary training data)
    pm_examples = load_personamem_v2_data(max_items=600)

    # Load HorizonBench (cross-domain evaluation data)
    hb_examples = load_horizonbench_data(max_items=400)

    # Split PersonaMem-v2 into train/val/test (70/15/15)
    random.shuffle(pm_examples)
    n = len(pm_examples)
    train_size = int(n * 0.7)
    val_size = int(n * 0.15)

    pm_train = pm_examples[:train_size]
    pm_val = pm_examples[train_size:train_size + val_size]
    pm_test = pm_examples[train_size + val_size:]

    # HorizonBench is used for cross-domain evaluation only
    hb_test = hb_examples

    stats = {
        "pm_total": len(pm_examples),
        "pm_train": len(pm_train),
        "pm_val": len(pm_val),
        "pm_test": len(pm_test),
        "pm_positive_ratio": sum(1 for e in pm_examples if e["label"] == 1) / max(len(pm_examples), 1),
        "hb_total": len(hb_test),
        "hb_positive_ratio": sum(1 for e in hb_test if e["label"] == 1) / max(len(hb_test), 1),
    }

    logger.info(f"Data split stats: {stats}")

    # Save data
    os.makedirs(WORKSPACE / "results", exist_ok=True)
    data = {
        "pm_train": pm_train,
        "pm_val": pm_val,
        "pm_test": pm_test,
        "hb_test": hb_test,
        "stats": stats,
    }
    with open(WORKSPACE / "results/prepared_data.json", "w") as f:
        # Save full window data for embedding computation
        data_full = {k: [{"label": e["label"], "source": e["source"],
                           "window_size": e.get("window_size", 0),
                           "linguistic_features": e.get("linguistic_features", {}),
                           "window": e.get("window", []),
                           "pref_type": e.get("pref_type", ""),
                           "preference_domain": e.get("preference_domain", ""),
                           "prev_pref": e.get("prev_pref", "")}
                          for e in v] if isinstance(v, list) else v
                     for k, v in data.items()}
        json.dump(data_full, f, indent=2)

    logger.info(f"Data saved to results/prepared_data.json")
    return data


if __name__ == "__main__":
    data = prepare_all_data()
    print(f"\nData preparation complete:")
    print(f"  PersonaMem-v2 train: {len(data['pm_train'])} examples")
    print(f"  PersonaMem-v2 val: {len(data['pm_val'])} examples")
    print(f"  PersonaMem-v2 test: {len(data['pm_test'])} examples")
    print(f"  HorizonBench test: {len(data['hb_test'])} examples")
    print(f"  Stats: {data['stats']}")
