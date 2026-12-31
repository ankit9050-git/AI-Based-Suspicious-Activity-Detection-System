import os
import sys
import numpy as np

def ensure_tfgpu_python():
    if os.name != "nt":
        return
    tfgpu_python = os.path.join(
        os.path.expanduser("~"),
        "anaconda3",
        "envs",
        "tfgpu",
        "python.exe",
    )
    if os.path.isfile(tfgpu_python):
        current_python = os.path.abspath(sys.executable)
        target_python = os.path.abspath(tfgpu_python)
        if current_python.lower() != target_python.lower():
            print("Switching to tfgpu Python:", target_python)
            os.execv(target_python, [target_python] + sys.argv)


ensure_tfgpu_python()

# Fix Windows DLL lookup for environments where zlibwapi.dll exists
# in another Python/conda environment (common during practical setups).
if os.name == "nt":
    candidate_dirs = [
        os.path.join(
            os.path.expanduser("~"),
            "anaconda3",
            "envs",
            "tfgpu",
            "Lib",
            "site-packages",
            "torch",
            "lib",
        ),
    ]
    for dll_dir in candidate_dirs:
        if os.path.isdir(dll_dir):
            os.add_dll_directory(dll_dir)

import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

from app_config import (
    TRAIN_DIR,
    TEST_DIR,
    IMG_SIZE,
    BATCH_SIZE,
    EPOCHS,
    MODEL_PATH,
    TARGET_CLASSES,
    CLASS_MAPPING,
)


def configure_runtime():
    gpus = tf.config.list_physical_devices("GPU")
    using_gpu = len(gpus) > 0
    print("TensorFlow version:", tf.__version__)
    print("GPUs detected by TensorFlow:", gpus)

    if using_gpu:
        # Allow TF to grow GPU memory as needed instead of reserving all memory at start.
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

    print("Using fixed batch size from config:", BATCH_SIZE)
    return BATCH_SIZE


def validate_dataset_folders():
    if not os.path.isdir(TRAIN_DIR):
        raise FileNotFoundError(f"Train directory not found: {TRAIN_DIR}")
    if not os.path.isdir(TEST_DIR):
        raise FileNotFoundError(f"Test directory not found: {TEST_DIR}")


def build_target_mappings():
    target_to_index = {name: i for i, name in enumerate(TARGET_CLASSES)}
    folder_to_index = {}

    for folder_name, mapped_label in CLASS_MAPPING.items():
        if mapped_label not in target_to_index:
            raise ValueError(
                f"Mapped label '{mapped_label}' is not in TARGET_CLASSES: {TARGET_CLASSES}"
            )
        folder_to_index[folder_name.lower()] = target_to_index[mapped_label]

    return target_to_index, folder_to_index


def build_datasets(folder_to_index, batch_size):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        labels="inferred",
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    train_class_names = train_ds.class_names
    test_class_names = test_ds.class_names
    print("Train folder classes:", train_class_names)
    print("Test folder classes:", test_class_names)

    # Convert original directory labels to final 3-class labels using CLASS_MAPPING.
    train_lookup = build_lookup_table(train_class_names, folder_to_index)
    test_lookup = build_lookup_table(test_class_names, folder_to_index)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(
        lambda x, y: (x, tf.gather(train_lookup, y)),
        num_parallel_calls=autotune,
    )
    test_ds = test_ds.map(
        lambda x, y: (x, tf.gather(test_lookup, y)),
        num_parallel_calls=autotune,
    )

    # Normalize to [0, 1]
    normalize = layers.Rescaling(1.0 / 255.0)
    train_ds = train_ds.map(
        lambda x, y: (normalize(x), y),
        num_parallel_calls=autotune,
    )
    test_ds = test_ds.map(
        lambda x, y: (normalize(x), y),
        num_parallel_calls=autotune,
    )

    # For very large datasets, in-memory cache can increase memory pressure.
    train_ds = train_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)

    train_batches = tf.data.experimental.cardinality(train_ds).numpy()
    test_batches = tf.data.experimental.cardinality(test_ds).numpy()
    print(f"Train batches/epoch: {train_batches} | Test batches: {test_batches}")

    return train_ds, test_ds


def build_lookup_table(class_names, folder_to_index):
    mapped_indices = []
    for name in class_names:
        key = name.lower()
        if key not in folder_to_index:
            raise ValueError(
                f"Folder '{name}' missing in CLASS_MAPPING. "
                "Add it in config.py and map it to Fighting/Shooting/Normal."
            )
        mapped_indices.append(folder_to_index[key])
    return tf.constant(mapped_indices, dtype=tf.int32)


def build_model(num_classes):
    model = models.Sequential(
        [
            layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_model(model, test_ds):
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_true.extend(labels.numpy())
        y_pred.extend(preds)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=TARGET_CLASSES))


def main():
    batch_size = configure_runtime()
    validate_dataset_folders()
    _, folder_to_index = build_target_mappings()
    train_ds, test_ds = build_datasets(folder_to_index, batch_size)

    model = build_model(num_classes=len(TARGET_CLASSES))
    model.summary()

    # early_stop = EarlyStopping(
    #     monitor = 'val_loss',
    #     patience = 3,
    #     restore_best_weights = True
    # )
    model.fit(train_ds, validation_data=test_ds, epochs=EPOCHS)

    loss, acc = model.evaluate(test_ds, verbose=1)
    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {acc:.4f}")

    evaluate_model(model, test_ds)
    model.save(MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
