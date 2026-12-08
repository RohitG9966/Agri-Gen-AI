# AgriGen AI Plant Disease Detection (Stage 4 ML Module)

This package implements TensorFlow/Keras MobileNetV2 transfer learning and evaluation for PlantVillage crop leaf disease classification.

## Expected Dataset Structure

Place the PlantVillage dataset under `backend/data/plantvillage/` (or configure `PLANTVILLAGE_DATASET_DIR` in `backend/.env`) with one subfolder per class:

```text
backend/data/plantvillage/
├── Apple___Apple_scab/
├── Apple___healthy/
├── Potato___Early_blight/
├── Tomato___Early_blight/
├── Tomato___healthy/
└── ...
```

## Training & Evaluation

Run from the `backend/` directory with the virtual environment activated:

```powershell
python -m ml.train --dataset-dir data/plantvillage --initial-epochs 10 --fine-tune-epochs 10
```

This generates (gitignored under `backend/ml/models/`):
- `crop_disease_mobilenetv2.keras` — Best checkpointed MobileNetV2 model (`val_accuracy`)
- `class_indices.json` — Index-to-crop/disease label mapping
- `evaluation_report.json` — Real training/validation accuracies, test accuracy, precision, recall, F1-score, confusion matrix, and classification report
