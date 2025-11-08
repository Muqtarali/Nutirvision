import os
import json
from typing import List

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import Counter


def normalize_label(name: str) -> str:
    """Normalize folder/class names to snake_case lowercase to match nutrition keys.
    E.g., "Paneer Curry" -> "paneer_curry", "Egg" -> "egg".
    """
    return name.strip().replace(" ", "_").replace("-", "_").lower()


def create_datasets(data_dir: str, img_size=(224, 224), batch_size=32, val_split=0.2, seed=1337):
    # Determine class_names explicitly and exclude helper/hidden folders like '_quarantine'
    raw_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    # Keep deterministic order
    raw_dirs.sort()
    class_names = [d for d in raw_dirs if not d.startswith("_")]

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        class_names=class_names,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        class_names=class_names,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )

    # Skip corrupted/empty files that may raise decode errors
    try:
        train_ds = train_ds.apply(tf.data.experimental.ignore_errors())
        val_ds = val_ds.apply(tf.data.experimental.ignore_errors())
    except Exception:
        # Fallback for newer TF versions where .apply(ignore_errors()) may not be present
        train_ds = train_ds.ignore_errors()
        val_ds = val_ds.ignore_errors()

    # Cache and prefetch for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names

def compute_class_weights(data_dir: str, class_names: List[str]) -> dict:
    """Compute class weights for imbalanced datasets."""
    counts = Counter()
    for idx, cname in enumerate(class_names):
        folder = os.path.join(data_dir, cname)
        if not os.path.isdir(folder):
            continue
        n_imgs = len([f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        counts[idx] = n_imgs
    total = sum(counts.values())
    n_classes = len(class_names)
    class_weights = {i: total/(n_classes * counts[i]) if counts[i] > 0 else 1.0 for i in range(n_classes)}
    return class_weights


def build_model(num_classes: int, img_size=(224, 224), use_augmentation: bool = True) -> tf.keras.Model:
    base_model = MobileNetV2(input_shape=(*img_size, 3), include_top=False, weights="imagenet")
    base_model.trainable = False  # start with frozen base

    inputs = layers.Input(shape=(*img_size, 3))
    # Optional data augmentation for training robustness
    if use_augmentation:
        aug = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ], name="data_augmentation")
        x = aug(inputs)
    else:
        x = inputs
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fine_tune(model: tf.keras.Model, base_unfreeze_at: int = 100, lr: float = 1e-4):
    """Optionally unfreeze top layers for fine-tuning."""
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2"):
            base_model = layer
            break
    if base_model is None:
        return model

    base_model.trainable = True
    # Freeze first N layers, fine-tune the rest
    for layer in base_model.layers[:base_unfreeze_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_labels(labels: List[str], out_path: str):
    norm_labels = [normalize_label(n) for n in labels]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(norm_labels, f, indent=2)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train food image classifier from directory")
    parser.add_argument("--data_dir", default=os.path.join(os.getcwd(), "food_dataset"), help="Path to dataset root with class subfolders")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--finetune_epochs", type=int, default=0, help="Additional fine-tuning epochs with partial unfreezing")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, nargs=2, default=(224, 224))
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--model_out", default=os.path.join(os.getcwd(), "food_classifier.h5"))
    parser.add_argument("--labels_out", default=os.path.join(os.getcwd(), "labels.json"))
    parser.add_argument("--no_aug", action="store_true", help="Disable data augmentation")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    print(f"Loading data from: {args.data_dir}")
    train_ds, val_ds, class_names = create_datasets(
        args.data_dir, img_size=tuple(args.img_size), batch_size=args.batch_size, val_split=args.val_split
    )
    print("Detected classes (folder order):", class_names)

    # Compute class weights for imbalanced data
    class_weights = compute_class_weights(args.data_dir, class_names)
    print("Class weights:", class_weights)

    model = build_model(num_classes=len(class_names), img_size=tuple(args.img_size), use_augmentation=(not args.no_aug))
    cb_early = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    cb_ckpt = tf.keras.callbacks.ModelCheckpoint(args.model_out, monitor="val_accuracy", save_best_only=True)

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=[cb_early, cb_ckpt], class_weight=class_weights)
    print("Training complete. Best model saved to:", args.model_out)

    if args.finetune_epochs > 0:
        print("Starting fine-tuning...")
        model = fine_tune(model)
        history_ft = model.fit(train_ds, validation_data=val_ds, epochs=args.finetune_epochs, callbacks=[cb_early, cb_ckpt], class_weight=class_weights)
        print("Fine-tuning complete. Best model saved to:", args.model_out)

    # Ensure final save (in case checkpoint didn't trigger on last epoch)
    model.save(args.model_out)
    print(f"Model saved to: {args.model_out}")

    save_labels(class_names, args.labels_out)
    print(f"Labels saved to: {args.labels_out}")


if __name__ == "__main__":
    main()
