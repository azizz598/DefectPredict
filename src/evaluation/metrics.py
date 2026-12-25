"""
Calcul standardise des metriques multiclasse et generation des matrices de confusion.
Projet : DefectPredict
Responsable : Hadil Mansour
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Objectifs previsionnels definis dans le cahier des charges (indicatifs)
TARGET_GOALS = {
    "accuracy": 0.90,
    "f1_macro": 0.85,
    "recall_macro": 0.85,
    "balanced_accuracy": 0.85,
}


def compute_metrics(
    y_true: np.ndarray | list,
    y_pred: np.ndarray | list,
    class_order: list[str],
) -> dict[str, float]:
    """Calcule toutes les metriques globales de classification multiclasse."""
    labels = list(range(len(class_order)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compute_per_class_report(
    y_true: np.ndarray | list,
    y_pred: np.ndarray | list,
    class_order: list[str],
) -> dict[str, Any]:
    """Retourne precision, recall, f1-score et support pour chaque classe."""
    labels = list(range(len(class_order)))
    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_order,
        output_dict=True,
        zero_division=0,
    )


def check_target_goals(metrics: dict[str, float]) -> dict[str, bool]:
    """Indique honnetement quels objectifs du projet sont atteints."""
    return {name: metrics[name] >= threshold for name, threshold in TARGET_GOALS.items()}


def save_confusion_matrix(
    y_true: np.ndarray | list,
    y_pred: np.ndarray | list,
    class_order: list[str],
    output_path: Path,
    title: str = "Matrice de confusion",
) -> Path:
    """Genere une figure claire avec les effectifs bruts et les rappels normalises par ligne."""
    labels = list(range(len(class_order)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, matrix, subtitle, fmt in [
        (axes[0], cm, "Effectifs bruts", "d"),
        (axes[1], cm_norm, "Normalisee par classe reelle (Recall)", ".2f"),
    ]:
        im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(subtitle, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        tick_marks = np.arange(len(class_order))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_order, rotation=45, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_order)
        ax.set_ylabel("Classe reelle")
        ax.set_xlabel("Classe predite")

        thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = format(matrix[i, j], fmt)
                ax.text(
                    j,
                    i,
                    val,
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > thresh else "black",
                    fontsize=9,
                )

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path