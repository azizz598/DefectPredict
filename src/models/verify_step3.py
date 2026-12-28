"""
Verification de l'Etape 3 :
- chargement des donnees & encodage fixe des classes
- preprocesseur ajuste sur X_train uniquement (aucun Data Leakage)
- repartition des classes dans les 5 folds stratifies
- calcul des metriques de src/evaluation/metrics.py
"""

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.models.data_loader import (
    decode_labels,
    encode_labels,
    get_cv_splitter,
    get_preprocessor,
    load_data,
)


def main() -> None:
    print("=" * 65)
    print("DefectPredict - Verification Etape 3 (Preprocessing & CV)")
    print("=" * 65)

    X_train, X_test, y_train, y_test, class_order = load_data()
    y_train_enc = encode_labels(y_train, class_order)
    y_test_enc = encode_labels(y_test, class_order)

    # Verification aller-retour encodage -> decodage
    assert np.array_equal(decode_labels(y_train_enc, class_order), y_train.to_numpy())
    assert np.array_equal(decode_labels(y_test_enc, class_order), y_test.to_numpy())
    print(f"[OK] Encodage fixe des classes (aller-retour exact) : {class_order}")

    # Verification du preprocesseur (fit sur X_train UNIQUEMENT)
    prep = get_preprocessor(scale=True)
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)
    feature_names_out = list(prep.get_feature_names_out())

    assert X_train_t.shape == X_train.shape
    assert X_test_t.shape == X_test.shape
    assert not np.isnan(X_train_t).any() and not np.isnan(X_test_t).any()

    # Les colonnes continues (25 premieres : 4 log_num + 21 num) ont mean~0 et std~1 sur TRAIN seul
    n_cont = 25
    train_mean_max = float(np.abs(X_train_t[:, :n_cont].mean(axis=0)).max())
    train_std_err = float(np.abs(X_train_t[:, :n_cont].std(axis=0) - 1.0).max())
    test_mean_max = float(np.abs(X_test_t[:, :n_cont].mean(axis=0)).max())
    print(f"[OK] Preprocesseur fit(X_train) -> shapes {X_train_t.shape} / {X_test_t.shape}, 0 NaN")
    print(f"     Colonnes de sortie ({len(feature_names_out)}) : conservees integralement")
    print(f"     Train (apres scaling) : max|mean|={train_mean_max:.2e}, max|std-1|={train_std_err:.2e}")
    print(f"     Test  (transform seul): max|mean|={test_mean_max:.4f} (non nul -> pas de fuite !)")

    # Verification des 5 folds stratifies sur X_train uniquement
    cv = get_cv_splitter(n_splits=5, random_state=42)
    fold_rows = []
    for fold_idx, (_, val_idx) in enumerate(cv.split(X_train, y_train_enc), start=1):
        counts = np.bincount(y_train_enc[val_idx], minlength=len(class_order))
        row = {"fold": fold_idx, "val_total": len(val_idx)}
        for idx, cls_name in enumerate(class_order):
            row[cls_name] = int(counts[idx])
        fold_rows.append(row)

    folds_df = pd.DataFrame(fold_rows)
    print("\n--- Repartition des classes en validation (5-fold CV stratifiee) ---")
    print(folds_df.to_string(index=False))

    # Sanity check du module de metriques (prediction parfaite = 1.0)
    perfect = compute_metrics(y_test_enc, y_test_enc, class_order)
    assert all(abs(v - 1.0) < 1e-12 for v in perfect.values())
    print("\n[OK] Module src/evaluation/metrics.py verifie (sanity check = 1.0).")
    print("=" * 65)
    print("SUCCES : Etape 3 prete pour l'entrainement des modeles (Etape 4).")


if __name__ == "__main__":
    main()