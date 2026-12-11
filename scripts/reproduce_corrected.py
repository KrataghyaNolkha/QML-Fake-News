from __future__ import annotations

"""
Corrected Protocol P2 for QML-Fake-News.

Protocol:
  * Build quantum fidelity Gram matrices with the repository's QuantumKernelFactory.
  * Train a dual C-SVM with a precomputed kernel and class_weight="balanced".
  * Select C separately for each kernel using stratified 3-fold CV and
    balanced accuracy.
  * Evaluate once on the held-out stratified test set.

Run from the repository root:
    python scripts/reproduce_corrected.py

Optional:
    python scripts/reproduce_corrected.py --data-csv data/facebook-fact-check.csv
    python scripts/reproduce_corrected.py --quick
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC

# Make `qmlfakenews` importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qmlfakenews.data import load_facebook_factcheck_csv, preprocess_facebook_factcheck
from qmlfakenews.preprocess import fit_transform_pca, pad_or_trim_features
from qmlfakenews.quantum_kernel import QuantumKernelFactory


C_GRID = np.logspace(-1, 4, 6)


def build_configurations(quick: bool = False) -> list[dict]:
    """Create a reproducible feature-map/PCA/qubit/repetition sweep.

    The full sweep mirrors the families described in the paper: four feature
    maps at depth 2, a depth sweep for Z/ZZ/Pauli-XYZ, and Pauli-XYZ
    PCA/qubit combinations. Duplicate Gram matrices are removed after
    construction, because different configurations can encode identical
    inputs/kernels.
    """
    if quick:
        return [
            {"feature_map": "z", "pca": 2, "qubits": 2, "reps": 2},
            {"feature_map": "zz", "pca": 2, "qubits": 2, "reps": 2},
            {"feature_map": "pauli_xyz", "pca": 2, "qubits": 2, "reps": 2},
            {"feature_map": "ry_custom", "pca": 2, "qubits": 2, "reps": 2},
        ]

    configs = []
    # Four feature maps at the reference depth.
    for fmap in ("z", "zz", "pauli_xyz", "ry_custom"):
        configs.append(
            {"feature_map": fmap, "pca": 2, "qubits": 2, "reps": 2}
        )

    # Circuit-depth sweep.
    for fmap in ("z", "zz", "pauli_xyz"):
        for reps in (1, 2, 4, 6):
            configs.append(
                {"feature_map": fmap, "pca": 2, "qubits": 2, "reps": reps}
            )

    # Pauli-XYZ PCA/qubit sweep (eight settings, up to four qubits).
    settings = [
        (2, 2), (2, 3), (2, 4),
        (3, 2), (3, 3), (3, 4),
        (4, 2), (4, 3),
    ]
    for pca_dim, qubits in settings:
        configs.append(
            {
                "feature_map": "pauli_xyz",
                "pca": pca_dim,
                "qubits": qubits,
                "reps": 2,
            }
        )
    return configs


def make_quantum_inputs(X_train, X_test, pca_dim: int, qubits: int):
    """Fit PCA/scaling on training data only, then pad/trim to qubit count."""
    transformed = fit_transform_pca(
        X_train, X_test, n_components=pca_dim, for_quantum=True
    )
    return (
        pad_or_trim_features(transformed.X_train, qubits),
        pad_or_trim_features(transformed.X_test, qubits),
    )


def compute_gram_matrices(X_train, X_test, configs, seed: int):
    """Compute train/train and test/train Gram matrices for every config."""
    matrices = []
    seen = set()

    for index, cfg in enumerate(configs, start=1):
        print(
            f"[{index}/{len(configs)}] Building {cfg['feature_map']} "
            f"(PCA={cfg['pca']}, qubits={cfg['qubits']}, reps={cfg['reps']})",
            flush=True,
        )
        Xq_train, Xq_test = make_quantum_inputs(
            X_train, X_test, cfg["pca"], cfg["qubits"]
        )
        kernel = QuantumKernelFactory(
            feature_map_name=cfg["feature_map"],
            num_qubits=cfg["qubits"],
            reps=cfg["reps"],
            seed=seed,
            noise_prob=0.0,
        ).build()

        K_train = np.asarray(
            kernel.evaluate(x_vec=Xq_train, y_vec=Xq_train), dtype=float
        )
        K_test = np.asarray(
            kernel.evaluate(x_vec=Xq_test, y_vec=Xq_train), dtype=float
        )

        # Numerical symmetrisation protects SVC from tiny floating-point
        # asymmetries in the training Gram matrix.
        K_train = (K_train + K_train.T) / 2.0
        np.fill_diagonal(K_train, 1.0)

        # Deduplicate exact/repeated Gram matrices using rounded values.
        fingerprint = np.round(K_train, decimals=10).tobytes()
        if fingerprint in seen:
            print("    Duplicate Gram matrix; skipping repeated configuration.")
            continue
        seen.add(fingerprint)

        matrices.append(
            {
                **cfg,
                "K_train": K_train,
                "K_test": K_test,
            }
        )
    return matrices


def choose_c_with_balanced_cv(K_train, y_train, c_grid, n_splits=3, seed=42):
    """Select C using precomputed-kernel SVC and balanced accuracy."""
    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    fold_scores = {float(c): [] for c in c_grid}

    for train_idx, valid_idx in splitter.split(K_train, y_train):
        K_fold_train = K_train[np.ix_(train_idx, train_idx)]
        K_fold_valid = K_train[np.ix_(valid_idx, train_idx)]
        y_fold_train = y_train[train_idx]
        y_fold_valid = y_train[valid_idx]

        for c in c_grid:
            model = SVC(
                C=float(c),
                kernel="precomputed",
                class_weight="balanced",
            )
            model.fit(K_fold_train, y_fold_train)
            predictions = model.predict(K_fold_valid)
            fold_scores[float(c)].append(
                balanced_accuracy_score(y_fold_valid, predictions)
            )

    mean_scores = {
        c: float(np.mean(scores)) for c, scores in fold_scores.items()
    }
    # In a tie, prefer the smaller C (stronger regularisation).
    best_c = max(mean_scores, key=lambda c: (mean_scores[c], -c))
    return best_c, mean_scores


def evaluate_protocol(K_train, K_test, y_train, y_test, c_grid, seed):
    best_c, cv_scores = choose_c_with_balanced_cv(
        K_train, y_train, c_grid, n_splits=3, seed=seed
    )
    model = SVC(
        C=float(best_c),
        kernel="precomputed",
        class_weight="balanced",
    )
    model.fit(K_train, y_train)
    predictions = model.predict(K_test)

    # Label ordering is explicit: -1 = false/mixed, +1 = mostly true.
    cm = confusion_matrix(y_test, predictions, labels=[-1, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "best_C": float(best_c),
        "cv_balanced_accuracy": float(cv_scores[best_c]),
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "test_MCC": float(matthews_corrcoef(y_test, predictions)),
        "tn_false_correct": int(tn),
        "fp_false_predicted_true": int(fp),
        "fn_true_predicted_false": int(fn),
        "tp_true_correct": int(tp),
        "n_support_vectors": int(model.n_support_.sum()),
        "cv_scores_by_C": json.dumps(
            {str(c): score for c, score in cv_scores.items()}
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run corrected Protocol P2: class-balanced precomputed C-SVM."
    )
    parser.add_argument(
        "--data-csv",
        type=Path,
        default=REPO_ROOT / "data" / "facebook-fact-check.csv",
        help="Path to the Facebook fact-check CSV.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--c-min", type=float, default=1e-1,
        help="Smallest C in the logarithmic tuning grid.",
    )
    parser.add_argument(
        "--c-max", type=float, default=1e4,
        help="Largest C in the logarithmic tuning grid.",
    )
    parser.add_argument("--c-points", type=int, default=6)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "protocol_p2",
    )
    args = parser.parse_args()

    if not args.data_csv.exists():
        raise FileNotFoundError(
            f"Dataset not found: {args.data_csv}\n"
            "Pass the correct location with --data-csv."
        )
    if args.c_min <= 0 or args.c_max <= 0 or args.c_min > args.c_max:
        raise ValueError("C grid bounds must be positive and c-min <= c-max.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = args.output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {args.data_csv}")
    raw_df = load_facebook_factcheck_csv(args.data_csv)
    X, y, _ = preprocess_facebook_factcheck(raw_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )
    print(
        f"Train: {len(y_train)} | Test: {len(y_test)} | "
        f"Train class counts: {dict(zip(*np.unique(y_train, return_counts=True)))}"
    )

    configs = build_configurations(quick=args.quick)
    matrices = compute_gram_matrices(
        X_train, X_test, configs, seed=args.seed
    )
    c_grid = np.logspace(
        np.log10(args.c_min), np.log10(args.c_max), args.c_points
    )

    result_rows = []
    for i, item in enumerate(matrices, start=1):
        print(
            f"\n[P2 {i}/{len(matrices)}] Training balanced C-SVM: "
            f"{item['feature_map']}, PCA={item['pca']}, "
            f"qubits={item['qubits']}, reps={item['reps']}",
            flush=True,
        )
        metrics = evaluate_protocol(
            item["K_train"],
            item["K_test"],
            y_train,
            y_test,
            c_grid,
            seed=args.seed,
        )
        row = {
            "feature_map": item["feature_map"],
            "pca_components": item["pca"],
            "qubits": item["qubits"],
            "reps": item["reps"],
            **metrics,
        }
        result_rows.append(row)
        print(
            f"    C={metrics['best_C']:g} | "
            f"BA={metrics['test_balanced_accuracy']:.4f} | "
            f"MCC={metrics['test_MCC']:.4f} | "
            f"Accuracy={metrics['test_accuracy']:.4f}"
        )

    results = pd.DataFrame(result_rows)
    results.to_csv(tables_dir / "protocol_p2_results.csv", index=False)

    run_info = {
        "protocol": "P2: dual C-SVM with precomputed quantum Gram matrix",
        "class_weight": "balanced",
        "cross_validation": "Stratified 3-fold CV on training Gram matrix",
        "selection_metric": "balanced_accuracy",
        "C_grid": [float(c) for c in c_grid],
        "seed": args.seed,
        "test_size": args.test_size,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_configurations_requested": int(len(configs)),
        "n_distinct_gram_matrices": int(len(matrices)),
        "label_mapping": {"-1": "mostly false / mixture", "1": "mostly true"},
    }
    (args.output_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2)
    )

    print("\nProtocol P2 complete.")
    print(f"Results: {tables_dir / 'protocol_p2_results.csv'}")
    print(f"Run details: {args.output_dir / 'run_info.json'}")
    print(
        "\nReminder: the C grid reaches its maximum at "
        f"{args.c_max:g}. If the selected C repeatedly hits that boundary, "
        "expand the search range and rerun."
    )


if __name__ == "__main__":
    main()
