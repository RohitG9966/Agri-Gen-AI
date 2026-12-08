"""Evaluation metrics, confusion matrix, and classification report utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def extract_training_history(
    history_stage1: tf.keras.callbacks.History | None,
    history_stage2: tf.keras.callbacks.History | None = None,
) -> dict[str, Any]:
    """Extract observed training and validation accuracy/loss metrics from Keras Histories."""
    combined_train_acc: list[float] = []
    combined_val_acc: list[float] = []
    combined_train_loss: list[float] = []
    combined_val_loss: list[float] = []

    for hist in (history_stage1, history_stage2):
        if hist is None:
            continue
        h = hist.history or {}
        combined_train_acc.extend([float(v) for v in h.get("accuracy", [])])
        combined_val_acc.extend([float(v) for v in h.get("val_accuracy", [])])
        combined_train_loss.extend([float(v) for v in h.get("loss", [])])
        combined_val_loss.extend([float(v) for v in h.get("val_loss", [])])

    return {
        "epochs_completed": len(combined_train_acc),
        "final_train_accuracy": combined_train_acc[-1] if combined_train_acc else None,
        "best_val_accuracy": max(combined_val_acc) if combined_val_acc else None,
        "final_val_accuracy": combined_val_acc[-1] if combined_val_acc else None,
        "history": {
            "accuracy": combined_train_acc,
            "val_accuracy": combined_val_acc,
            "loss": combined_train_loss,
            "val_loss": combined_val_loss,
        },
    }


def evaluate_predictions(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1-score, confusion matrix, and report."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))

    test_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )

    return {
        "test_accuracy": round(test_acc, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1_score": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1_score": round(float(weighted_f1), 6),
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def evaluate_model(
    model: tf.keras.Model,
    test_dataset: tf.data.Dataset,
    class_names: list[str],
) -> dict[str, Any]:
    """Run inference on an independent test dataset and return full evaluation metrics."""
    y_true: list[int] = []
    y_pred: list[int] = []

    for batch_images, batch_labels in test_dataset:
        probs = model.predict(batch_images, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_true.extend(batch_labels.numpy().tolist())
        y_pred.extend(preds.tolist())

    if not y_true:
        raise ValueError("Test dataset yielded zero samples for evaluation.")

    return evaluate_predictions(y_true, y_pred, class_names)
