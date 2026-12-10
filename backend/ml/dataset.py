"""PlantVillage dataset loading, splitting, augmentation, and image preprocessing."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps, UnidentifiedImageError

if TYPE_CHECKING:
    import numpy as np
    import tensorflow as tf

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_IMAGE_SIZE = (224, 224)


class InvalidImageError(ValueError):
    """Raised when uploaded or input image bytes cannot be decoded safely."""


def parse_plantvillage_label(raw_label: str) -> dict[str, Any]:
    """Parse a PlantVillage class folder name into crop, disease, and health status."""
    cleaned = (raw_label or "").strip()
    if "___" in cleaned:
        crop_part, disease_part = cleaned.split("___", 1)
    elif "__" in cleaned:
        crop_part, disease_part = cleaned.split("__", 1)
    else:
        crop_part, disease_part = "Unknown Crop", cleaned

    crop = crop_part.replace("_", " ").strip()
    disease_raw = disease_part.replace("_", " ").strip()
    is_healthy = disease_raw.lower() == "healthy"
    disease = "Healthy" if is_healthy else disease_raw

    return {
        "raw_label": cleaned,
        "crop": crop,
        "disease": disease,
        "is_healthy": is_healthy,
    }


def discover_plantvillage_classes(
    dataset_dir: str | Path,
) -> tuple[list[str], list[str], list[int]]:
    """Discover PlantVillage class folders and collect image paths + integer labels."""
    root = Path(dataset_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"PlantVillage dataset directory not found: '{root}'. "
            "Place class subdirectories (e.g., Tomato___Early_blight/) inside this folder."
        )

    class_dirs = sorted(
        [
            entry
            for entry in root.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        ],
        key=lambda p: p.name,
    )

    class_names: list[str] = []
    file_paths: list[str] = []
    labels: list[int] = []

    for class_dir in class_dirs:
        images = sorted(
            [
                img
                for img in class_dir.rglob("*")
                if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )
        if not images:
            continue
        class_idx = len(class_names)
        class_names.append(class_dir.name)
        for img_path in images:
            file_paths.append(str(img_path))
            labels.append(class_idx)

    if len(class_names) < 2:
        raise ValueError(
            f"Found {len(class_names)} valid class folder(s) in '{root}'. "
            "At least 2 class folders containing images are required for classification."
        )

    return class_names, file_paths, labels


def split_dataset(
    file_paths: list[str],
    labels: list[int],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, tuple[list[str], list[int]]]:
    """Split file paths and labels into reproducible train, validation, and test sets."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    if len(file_paths) != len(labels) or len(file_paths) < 3:
        raise ValueError("Dataset must contain at least 3 matched image paths and labels.")

    def _safe_split(
        x_items: list[str],
        y_items: list[int],
        test_size: float,
    ) -> tuple[list[str], list[str], list[int], list[int]]:
        import numpy as np
        from sklearn.model_selection import train_test_split

        unique_classes, counts = np.unique(y_items, return_counts=True)
        n_test = int(round(len(x_items) * test_size))
        can_stratify = (
            len(unique_classes) > 1
            and np.min(counts) >= 2
            and n_test >= len(unique_classes)
            and (len(x_items) - n_test) >= len(unique_classes)
        )
        return train_test_split(
            x_items,
            y_items,
            test_size=test_size,
            random_state=random_state,
            stratify=y_items if can_stratify else None,
        )

    x_train, x_temp, y_train, y_temp = _safe_split(
        file_paths, labels, test_size=(val_ratio + test_ratio)
    )
    relative_test = test_ratio / (val_ratio + test_ratio)
    x_val, x_test, y_val, y_test = _safe_split(
        x_temp, y_temp, test_size=relative_test
    )

    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
    }


def build_data_augmentation() -> tf.keras.Sequential:
    """Create training-only image augmentation layers operating on [0, 255] RGB images."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="plantvillage_augmentation",
    )


def create_tf_dataset(
    file_paths: list[str],
    labels: list[int],
    *,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
) -> tf.data.Dataset:
    """Build a preprocessed tf.data.Dataset pipeline for MobileNetV2."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=max(len(file_paths), 1), seed=42)

    def _load_and_resize(path: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(image, image_size, method=tf.image.ResizeMethod.BILINEAR)
        image = tf.cast(image, tf.float32)
        return image, label

    ds = ds.map(_load_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if augment:
        aug_layer = build_data_augmentation()
        ds = ds.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.map(
        lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def prepare_plantvillage_datasets(
    dataset_dir: str | Path,
    *,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, Any]:
    """Discover classes, split into train/val/test, and construct tf.data pipelines."""
    class_names, file_paths, labels = discover_plantvillage_classes(dataset_dir)
    splits = split_dataset(
        file_paths,
        labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )

    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    x_test, y_test = splits["test"]

    return {
        "class_names": class_names,
        "num_classes": len(class_names),
        "counts": {
            "total": len(file_paths),
            "train": len(x_train),
            "val": len(x_val),
            "test": len(x_test),
        },
        "train_ds": create_tf_dataset(
            x_train,
            y_train,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True,
            augment=True,
        ),
        "val_ds": create_tf_dataset(
            x_val,
            y_val,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
            augment=False,
        ),
        "test_ds": create_tf_dataset(
            x_test,
            y_test,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
            augment=False,
        ),
    }


def preprocess_image_bytes(
    image_bytes: bytes,
    *,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate uploaded image bytes and preprocess to (1, H, W, 3) MobileNetV2 input."""
    if not image_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    try:
        with Image.open(BytesIO(image_bytes)) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "Invalid or corrupted image file. Please upload a valid JPEG, PNG, BMP, or WEBP leaf photo."
        ) from exc

    if image_format not in {"JPEG", "PNG", "BMP", "WEBP"}:
        raise InvalidImageError(
            f"Unsupported image format '{image_format or 'unknown'}'. "
            "Supported formats: JPEG, PNG, BMP, WEBP."
        )

    import numpy as np
    import tensorflow as tf

    decoded = None
    resized = None
    float_img = None
    batched = None
    try:
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                exif = img.getexif()
                orientation = exif.get(274, 1) if exif else 1
                oriented = ImageOps.exif_transpose(img)
                orig_width, orig_height = oriented.size
                if orig_width <= 0 or orig_height <= 0:
                    raise InvalidImageError("Image has invalid dimensions.")

                if image_format in {"JPEG", "PNG", "BMP"} and orientation == 1:
                    decoded = tf.io.decode_image(
                        image_bytes, channels=3, expand_animations=False
                    )
                else:
                    rgb_img = oriented.convert("RGB")
                    decoded = tf.convert_to_tensor(
                        np.asarray(rgb_img, dtype=np.uint8), dtype=tf.uint8
                    )
        except InvalidImageError:
            raise
        except (OSError, ValueError, tf.errors.InvalidArgumentError) as exc:
            raise InvalidImageError("Failed to decode image pixels safely.") from exc

        resized = tf.image.resize(
            decoded, target_size, method=tf.image.ResizeMethod.BILINEAR
        )
        float_img = tf.cast(resized, tf.float32)
        batched = tf.expand_dims(float_img, axis=0)
        preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(batched).numpy()
        return preprocessed, {
            "format": image_format,
            "original_width": orig_width,
            "original_height": orig_height,
            "processed_shape": list(preprocessed.shape),
        }
    finally:
        del decoded, resized, float_img, batched
