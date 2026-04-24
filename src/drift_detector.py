"""
HERALD Drift Detector: Hindsight-supervised preference drift detection.

Two classifiers:
  1. TPD (baseline): Logistic regression on handcrafted linguistic features
  2. HERALD: Gradient Boosting on sentence-BERT embeddings + trajectory features

Training data: hindsight-labeled windows from data_preparation.py
"""

import os
import json
import logging
import numpy as np
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import scipy.stats as stats

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

WORKSPACE = Path("/workspaces/hindsight_supervised_pre_corre_20260424_055852_b83fb505")
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def get_ling_feature_vector(example: Dict) -> np.ndarray:
    """Extract linguistic feature vector for TPD baseline."""
    lf = example.get("linguistic_features", {})
    if not lf:
        from data_preparation import extract_linguistic_features
        lf = extract_linguistic_features(example.get("window", []))

    feature_names = ["hedging_score", "negation_rate", "uncertainty_score",
                     "temporal_qualifier_score", "avg_turn_length",
                     "turn_length_variance", "engagement_decay",
                     "sentiment_negative_ratio"]
    return np.array([lf.get(k, 0.0) for k in feature_names], dtype=np.float32)


def get_embedding_features(window: List[str], model) -> np.ndarray:
    """Compute sentence embedding features for HERALD."""
    if not window:
        return np.zeros(384 + 10, dtype=np.float32)

    # Embed each turn
    embeddings = model.encode(window, show_progress_bar=False,
                               batch_size=32, normalize_embeddings=True)

    # Mean embedding
    mean_emb = np.mean(embeddings, axis=0)

    # Trajectory features
    if len(embeddings) > 1:
        # Variance across turns
        emb_variance = np.var(embeddings, axis=0).mean()
        # Pairwise cosine similarities (consecutive turns)
        consecutive_sims = []
        for i in range(len(embeddings) - 1):
            sim = np.dot(embeddings[i], embeddings[i+1])
            consecutive_sims.append(sim)
        avg_consecutive_sim = np.mean(consecutive_sims)
        # Drift velocity: how much the embedding shifts across the window
        first_half = np.mean(embeddings[:len(embeddings)//2], axis=0)
        second_half = np.mean(embeddings[len(embeddings)//2:], axis=0)
        drift_velocity = 1.0 - np.dot(first_half, second_half)
        # Coherence: std of cosine sims (high = erratic, low = consistent)
        sim_std = np.std(consecutive_sims) if len(consecutive_sims) > 1 else 0.0
        # Final turn distance from mean
        final_dist = 1.0 - np.dot(embeddings[-1], mean_emb)
    else:
        emb_variance = 0.0
        avg_consecutive_sim = 1.0
        drift_velocity = 0.0
        sim_std = 0.0
        final_dist = 0.0

    # Combine mean embedding + trajectory features
    trajectory_features = np.array([
        emb_variance,
        avg_consecutive_sim,
        drift_velocity,
        sim_std,
        final_dist,
        float(len(window)),  # window length
        # Additional: entropy of embedding components (proxy for uncertainty)
        float(np.std(mean_emb)),
        float(np.max(mean_emb) - np.min(mean_emb)),
        float(np.sum(mean_emb > 0) / len(mean_emb)),  # fraction positive
        float(np.linalg.norm(mean_emb)),  # norm
    ], dtype=np.float32)

    return np.concatenate([mean_emb, trajectory_features])


def prepare_features(examples: List[Dict], model=None, use_embeddings: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare feature matrix and labels."""
    X_ling = np.array([get_ling_feature_vector(e) for e in examples])
    y = np.array([e["label"] for e in examples])

    if use_embeddings and model is not None:
        logger.info(f"Computing embeddings for {len(examples)} examples...")
        X_emb = []
        for i, e in enumerate(examples):
            if i % 100 == 0:
                logger.info(f"  Embedding {i}/{len(examples)}...")
            emb = get_embedding_features(e.get("window", []), model)
            X_emb.append(emb)
        X_emb = np.array(X_emb)
        X = np.concatenate([X_ling, X_emb], axis=1)
    else:
        X = X_ling

    return X, y


def train_tpd_baseline(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    """Train TPD (hand-engineered features) baseline."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED,
                                    class_weight="balanced")),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def train_herald_detector(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    """Train HERALD drift detector (GB on embeddings + ling features)."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4,
            subsample=0.8, random_state=RANDOM_SEED,
        )),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str = "Model") -> Dict:
    """Compute comprehensive evaluation metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)

    # False positive rate: FP / (FP + TN)
    cm = confusion_matrix(y_test, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / max(fp + tn, 1)
    else:
        fpr = 0.0

    # DeLong test: H0: AUC = 0.5
    # Approximate: bootstrap
    n_boot = 200
    boot_aucs = []
    rng = np.random.RandomState(RANDOM_SEED)
    for _ in range(n_boot):
        idx = rng.choice(len(y_test), size=len(y_test), replace=True)
        if len(np.unique(y_test[idx])) < 2:
            continue
        boot_aucs.append(roc_auc_score(y_test[idx], y_prob[idx]))
    boot_aucs = np.array(boot_aucs)
    auc_ci_low = np.percentile(boot_aucs, 2.5)
    auc_ci_high = np.percentile(boot_aucs, 97.5)

    # p-value: fraction of bootstrap samples where AUC <= 0.5
    p_value_auc = np.mean(boot_aucs <= 0.5)

    results = {
        "model": model_name,
        "auc_roc": float(auc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "auc_ci_low": float(auc_ci_low),
        "auc_ci_high": float(auc_ci_high),
        "p_value_auc": float(p_value_auc),
        "n_test": int(len(y_test)),
        "n_positive": int(y_test.sum()),
    }

    logger.info(f"{model_name}: AUC={auc:.3f} [{auc_ci_low:.3f}, {auc_ci_high:.3f}], "
                f"F1={f1:.3f}, FPR={fpr:.3f}, p={p_value_auc:.4f}")

    return results


def estimate_detection_lead_time(examples: List[Dict], model,
                                  X: np.ndarray, threshold: float = 0.5) -> Dict:
    """
    Estimate how many turns before the correction the model detects drift.
    For each positive example, the correction_idx tells us the true correction turn.
    The model fires at the window end → detection_lead = k (window_size).
    """
    positive_examples = [(i, e) for i, e in enumerate(examples) if e["label"] == 1]
    if not positive_examples:
        return {"mean": 0, "median": 0, "p25": 0, "p75": 0, "n": 0}

    probs = model.predict_proba(X)[:, 1]
    lead_times = []

    for i, e in positive_examples:
        prob = probs[i]
        window_size = e.get("window_size", 10)
        if prob >= threshold:
            # Detection fired → lead time = window_size (turns before correction)
            lead_times.append(window_size)
        else:
            # Missed detection → lead time = 0
            lead_times.append(0)

    return {
        "mean": float(np.mean(lead_times)),
        "median": float(np.median(lead_times)),
        "p25": float(np.percentile(lead_times, 25)),
        "p75": float(np.percentile(lead_times, 75)),
        "n": int(len(lead_times)),
        "detection_rate": float(np.mean([l > 0 for l in lead_times])),
    }


def calibrate_threshold(model, X_val: np.ndarray, y_val: np.ndarray,
                          target_fpr: float = 0.15) -> float:
    """Calibrate decision threshold to meet target FPR constraint."""
    y_prob = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.1, 0.9, 100)
    best_threshold = 0.5
    best_f1 = 0.0

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        cm = confusion_matrix(y_val, y_pred)
        if cm.shape != (2, 2):
            continue
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / max(fp + tn, 1)
        if fpr <= target_fpr:
            f1 = f1_score(y_val, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t

    logger.info(f"Calibrated threshold: {best_threshold:.3f} (target FPR<={target_fpr})")
    return best_threshold


def run_full_training_evaluation(data: Dict) -> Dict:
    """Run full training and evaluation pipeline."""
    logger.info("=" * 60)
    logger.info("Training and evaluating HERALD drift detector")
    logger.info("=" * 60)

    # Load sentence transformer model
    logger.info("Loading sentence transformer model...")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
        use_embeddings = True
        logger.info("Sentence transformer loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load sentence transformer: {e}. Using linguistic features only.")
        model = None
        use_embeddings = False

    pm_train = data["pm_train"]
    pm_val = data["pm_val"]
    pm_test = data["pm_test"]
    hb_test = data["hb_test"]

    logger.info(f"Training set: {len(pm_train)} examples, "
                f"positive ratio: {np.mean([e['label'] for e in pm_train]):.2f}")

    # Prepare features
    logger.info("Preparing features for training set...")
    X_train, y_train = prepare_features(pm_train, model, use_embeddings)
    logger.info("Preparing features for validation set...")
    X_val, y_val = prepare_features(pm_val, model, use_embeddings)
    logger.info("Preparing features for PersonaMem-v2 test set...")
    X_pm_test, y_pm_test = prepare_features(pm_test, model, use_embeddings)
    logger.info("Preparing features for HorizonBench test set...")
    X_hb_test, y_hb_test = prepare_features(hb_test, model, use_embeddings)

    # Train TPD (linguistic features only — first 8 columns)
    logger.info("Training TPD baseline (hand-engineered features)...")
    X_train_ling = X_train[:, :8]
    X_val_ling = X_val[:, :8]
    X_pm_test_ling = X_pm_test[:, :8]
    X_hb_test_ling = X_hb_test[:, :8]

    tpd_model = train_tpd_baseline(X_train_ling, y_train)

    # Train HERALD (all features)
    logger.info("Training HERALD drift detector (hindsight-supervised)...")
    herald_model = train_herald_detector(X_train, y_train)

    # Calibrate threshold
    calibrated_threshold = calibrate_threshold(herald_model, X_val, y_val, target_fpr=0.15)

    # Evaluate both models on PersonaMem-v2 test
    logger.info("\n--- PersonaMem-v2 Test Evaluation ---")
    tpd_pm_results = evaluate_model(tpd_model, X_pm_test_ling, y_pm_test, "TPD (PM-v2)")
    herald_pm_results = evaluate_model(herald_model, X_pm_test, y_pm_test, "HERALD (PM-v2)")

    # Evaluate on HorizonBench (cross-domain generalization)
    logger.info("\n--- HorizonBench Cross-Domain Evaluation ---")
    tpd_hb_results = evaluate_model(tpd_model, X_hb_test_ling, y_hb_test, "TPD (HB)")
    herald_hb_results = evaluate_model(herald_model, X_hb_test, y_hb_test, "HERALD (HB)")

    # Lead time estimation
    logger.info("\n--- Detection Lead Time Analysis ---")
    pm_positive_test = [e for e in pm_test if e["label"] == 1]
    pm_positive_X = X_pm_test[[i for i, e in enumerate(pm_test) if e["label"] == 1]]

    herald_lead = estimate_detection_lead_time(
        pm_test, herald_model, X_pm_test, calibrated_threshold
    )
    tpd_lead = estimate_detection_lead_time(
        pm_test, tpd_model, X_pm_test_ling[:, :8] if X_pm_test_ling.ndim > 1 else X_pm_test_ling,
        threshold=0.5
    )

    logger.info(f"HERALD lead time: median={herald_lead['median']:.1f} turns, "
                f"mean={herald_lead['mean']:.1f} turns")
    logger.info(f"TPD lead time: median={tpd_lead['median']:.1f} turns, "
                f"mean={tpd_lead['mean']:.1f} turns")

    # Cross-dataset generalization ratio
    hb_generalization_ratio = (
        herald_hb_results["auc_roc"] / max(herald_pm_results["auc_roc"], 0.01)
    )
    logger.info(f"\nCross-dataset generalization ratio: {hb_generalization_ratio:.2f} "
                f"(HERALD HB AUC / HERALD PM AUC)")

    results = {
        "tpd_pm_test": tpd_pm_results,
        "herald_pm_test": herald_pm_results,
        "tpd_hb_test": tpd_hb_results,
        "herald_hb_test": herald_hb_results,
        "herald_lead_time": herald_lead,
        "tpd_lead_time": tpd_lead,
        "calibrated_threshold": calibrated_threshold,
        "cross_dataset_generalization_ratio": float(hb_generalization_ratio),
        "n_features": int(X_train.shape[1]),
        "use_embeddings": use_embeddings,
    }

    # Save results
    with open(WORKSPACE / "results/drift_detector_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to results/drift_detector_results.json")

    # Save models (lightweight: just the probabilities on test sets for analysis)
    pm_test_probs = herald_model.predict_proba(X_pm_test)[:, 1].tolist()
    hb_test_probs = herald_model.predict_proba(X_hb_test)[:, 1].tolist()

    with open(WORKSPACE / "results/detector_probabilities.json", "w") as f:
        json.dump({
            "pm_test_labels": y_pm_test.tolist(),
            "pm_test_probs_herald": pm_test_probs,
            "pm_test_probs_tpd": tpd_model.predict_proba(X_pm_test_ling)[:, 1].tolist(),
            "hb_test_labels": y_hb_test.tolist(),
            "hb_test_probs_herald": hb_test_probs,
        }, f)
    logger.info("Probabilities saved to results/detector_probabilities.json")

    return results, herald_model, tpd_model, {
        "X_pm_test": X_pm_test, "y_pm_test": y_pm_test,
        "X_hb_test": X_hb_test, "y_hb_test": y_hb_test,
        "X_pm_test_ling": X_pm_test_ling,
        "X_hb_test_ling": X_hb_test_ling,
        "pm_test": pm_test, "hb_test": hb_test,
        "calibrated_threshold": calibrated_threshold,
    }


if __name__ == "__main__":
    # Load prepared data
    with open(WORKSPACE / "results/prepared_data.json") as f:
        data = json.load(f)
    results = run_full_training_evaluation(data)
    print("\nDrift detector evaluation complete!")
    for k, v in results[0].items():
        if isinstance(v, dict):
            print(f"  {k}: {v}")
