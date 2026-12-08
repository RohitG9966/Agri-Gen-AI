"""MobileNetV2 transfer-learning architecture for plant disease classification."""

from __future__ import annotations

import tensorflow as tf


def build_mobilenetv2_model(
    *,
    num_classes: int,
    image_size: int = 224,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
    trainable_base: bool = False,
    base_weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build and compile a MobileNetV2 transfer-learning classifier."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    input_shape = (image_size, image_size, 3)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=base_weights,
    )
    base_model.trainable = trainable_base

    inputs = tf.keras.Input(shape=input_shape, name="leaf_image")
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(dropout_rate * 0.6, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="disease_probabilities"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="agrigen_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_fine_tuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    *,
    unfreeze_from_layer: int = -30,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """Unfreeze top layers of MobileNetV2 (keeping BatchNorm frozen) for fine-tuning."""
    base_model.trainable = True
    total_layers = len(base_model.layers)
    cutoff = (
        max(0, total_layers + unfreeze_from_layer)
        if unfreeze_from_layer < 0
        else min(total_layers, unfreeze_from_layer)
    )

    for idx, layer in enumerate(base_model.layers):
        if idx < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
