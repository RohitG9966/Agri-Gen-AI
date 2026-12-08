"""Training and fine-tuning CLI script for AgriGen AI MobileNetV2 on PlantVillage."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tensorflow as tf

from config import Config
from ml.dataset import parse_plantvillage_label, prepare_plantvillage_datasets
from ml.evaluate import evaluate_model, extract_training_history
from ml.model import build_mobilenetv2_model, unfreeze_for_fine_tuning


def train_and_evaluate(
    *,
    dataset_dir: str | Path,
    model_output_path: str | Path,
    class_indices_path: str | Path,
    evaluation_report_path: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    initial_epochs: int = 10,
    fine_tune_epochs: int = 10,
    base_weights: str | None = "imagenet",
) -> dict[str, Any]:
    """Train MobileNetV2 with transfer learning + fine-tuning and save artifacts."""
    prepared = prepare_plantvillage_datasets(
        dataset_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )

    class_names: list[str] = prepared["class_names"]
    num_classes: int = prepared["num_classes"]

    model_path = Path(model_output_path).resolve()
    classes_path = Path(class_indices_path).resolve()
    eval_path = Path(evaluation_report_path).resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    classes_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    model, base_model = build_mobilenetv2_model(
        num_classes=num_classes,
        image_size=image_size,
        trainable_base=False,
        base_weights=base_weights,
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
    ]

    history_stage1 = model.fit(
        prepared["train_ds"],
        validation_data=prepared["val_ds"],
        epochs=initial_epochs,
        callbacks=callbacks,
    )

    history_stage2 = None
    if fine_tune_epochs > 0:
        unfreeze_for_fine_tuning(model, base_model)
        history_stage2 = model.fit(
            prepared["train_ds"],
            validation_data=prepared["val_ds"],
            epochs=initial_epochs + fine_tune_epochs,
            initial_epoch=len(history_stage1.epoch),
            callbacks=callbacks,
        )

    best_model = (
        tf.keras.models.load_model(str(model_path))
        if model_path.is_file()
        else model
    )
    if not model_path.is_file():
        best_model.save(str(model_path))

    test_metrics = evaluate_model(best_model, prepared["test_ds"], class_names)
    training_metrics = extract_training_history(history_stage1, history_stage2)

    class_mapping = {
        str(idx): parse_plantvillage_label(name) for idx, name in enumerate(class_names)
    }
    classes_path.write_text(json.dumps(class_mapping, indent=2), encoding="utf-8")

    report = {
        "model_architecture": "MobileNetV2 (ImageNet Transfer Learning)",
        "image_size": image_size,
        "num_classes": num_classes,
        "dataset_counts": prepared["counts"],
        "training": training_metrics,
        "evaluation": test_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train AgriGen AI MobileNetV2 on the PlantVillage dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        default=Config.PLANTVILLAGE_DATASET_DIR,
        help="Path to PlantVillage class folders.",
    )
    parser.add_argument(
        "--model-path",
        default=Config.ML_MODEL_PATH,
        help="Output .keras model file path.",
    )
    parser.add_argument(
        "--class-indices-path",
        default=Config.ML_CLASS_INDICES_PATH,
        help="Output class_indices.json file path.",
    )
    parser.add_argument(
        "--eval-report-path",
        default=Config.ML_EVALUATION_REPORT_PATH,
        help="Output evaluation_report.json file path.",
    )
    parser.add_argument("--image-size", type=int, default=Config.ML_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=Config.ML_BATCH_SIZE)
    parser.add_argument("--initial-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    args = parser.parse_args()

    report = train_and_evaluate(
        dataset_dir=args.dataset_dir,
        model_output_path=args.model_path,
        class_indices_path=args.class_indices_path,
        evaluation_report_path=args.eval_report_path,
        image_size=args.image_size,
        batch_size=args.batch_size,
        initial_epochs=args.initial_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
    )
    print(
        f"Training complete. Test accuracy: {report['evaluation']['test_accuracy']:.4f}, "
        f"Macro F1: {report['evaluation']['macro_f1_score']:.4f}"
    )


if __name__ == "__main__":
    main()
