import os
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

PROJECT_DIR = "/content/drive/MyDrive/skin_disease_genai"
IMAGE_DIR = os.path.join(PROJECT_DIR, "images")
CSV_PATH = os.path.join(PROJECT_DIR, "metadata.csv")  # Auto-detected if only 1 CSV exists in PROJECT_DIR
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
HEAD_EPOCHS = 25
FINE_TUNE_EPOCHS = 8
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# HELPERS
def normalize_filename(value) -> str:
    """Return just the filename, handling both Windows and POSIX separators."""
    if pd.isna(value):
        return ""
    return Path(str(value).strip().replace("\\", "/")).name


def is_present(series: pd.Series) -> pd.Series:
    """True where values are non-null and not blank/whitespace/'nan'."""
    text = series.astype(str).str.strip()
    return series.notna() & (text != "") & (text.str.lower() != "nan")


def resolve_csv_path(project_dir: str, configured_path: str) -> str:
    """Use CSV_PATH if present; otherwise pick the sole CSV inside PROJECT_DIR."""
    if os.path.isfile(configured_path):
        return configured_path

    candidates = sorted(
        os.path.join(project_dir, f)
        for f in os.listdir(project_dir)
        if f.lower().endswith(".csv") and os.path.isfile(os.path.join(project_dir, f))
    )

    if len(candidates) == 1:
        print(f"Auto-detected metadata CSV: {candidates[0]}")
        return candidates[0]

    raise FileNotFoundError(
        f"Metadata CSV not found at {configured_path}. "
        f"CSV files found in {project_dir}: {candidates}. "
        "Update CSV_PATH at the top of the script."
    )


def strip_copy_suffix(stem: str) -> str:
    """Strip one trailing browser/OS copy suffix such as ' (1)' or '_copy'."""
    updated = re.sub(r"\s*\(\d+\)$", "", stem)
    if updated != stem:
        return updated.strip()
    updated = re.sub(r"[\s_-]*copy(?:[\s_-]*\d+)?$", "", stem, flags=re.IGNORECASE)
    return updated.strip()


def repair_metadata(metadata: pd.DataFrame, image_df: pd.DataFrame) -> pd.DataFrame:
    """
    Match image files to metadata and auto-repair copied filenames
    (e.g. 'TC (192) (1).jpg' -> inherits source metadata from 'TC (192).jpg')
    so duplicates stay in the same group and avoid train/test leakage.
    """
    meta = metadata.copy()

    if "Image_filename" not in meta.columns:
        raise ValueError("Metadata CSV is missing the required 'Image_filename' column.")

    meta["Image_filename"] = meta["Image_filename"].map(normalize_filename)
    if "Source_Image_filename" in meta.columns:
        meta["Source_Image_filename"] = meta["Source_Image_filename"].map(normalize_filename)

    meta["_match_key"] = meta["Image_filename"].str.lower()
    meta = meta.drop_duplicates(subset=["_match_key"], keep="first").reset_index(drop=True)

    by_name = {row["_match_key"]: row for _, row in meta.iterrows()}
    by_class_and_name = {}
    class_col = "Folder_name" if "Folder_name" in meta.columns else ("Diagnosis" if "Diagnosis" in meta.columns else None)
    if class_col is not None:
        for _, row in meta.iterrows():
            key = (str(row[class_col]).strip().lower(), row["_match_key"])
            by_class_and_name[key] = row

    repaired_rows = []
    still_unmatched = []

    for _, img_row in image_df.iterrows():
        match_key = img_row["_match_key"]
        if match_key in by_name:
            continue

        ext = Path(img_row["filename"]).suffix
        current_stem = Path(img_row["filename"]).stem
        src_row = None

        while True:
            candidate_stem = strip_copy_suffix(current_stem)
            if candidate_stem == current_stem or candidate_stem == "":
                break
            candidate_key = f"{candidate_stem}{ext}".lower()
            src_row = (
                by_class_and_name.get((img_row["label"].lower(), candidate_key))
                or by_name.get(candidate_key)
            )
            if src_row is not None:
                break
            current_stem = candidate_stem

        if src_row is None:
            still_unmatched.append(img_row["path"])
            continue

        new_row = src_row.copy()
        new_row["Image_filename"] = img_row["filename"]
        new_row["_match_key"] = match_key
        if "Folder_name" in new_row.index:
            new_row["Folder_name"] = img_row["label"]
        if "Diagnosis" in new_row.index:
            new_row["Diagnosis"] = img_row["label"]
        if "Relative_path" in new_row.index:
            new_row["Relative_path"] = f"{img_row['label']}/{img_row['filename']}"
        if "Is_Duplicate" in new_row.index:
            new_row["Is_Duplicate"] = True
        if "Source_Image_filename" in new_row.index:
            src_val = str(src_row["Source_Image_filename"]).strip()
            if src_val == "" or src_val.lower() == "nan":
                new_row["Source_Image_filename"] = src_row["Image_filename"]

        repaired_rows.append(new_row)
        print(
            f"Repaired unmatched copy: '{img_row['filename']}' "
            f"-> linked to '{src_row['Image_filename']}'"
        )

    if still_unmatched:
        print("\nUnmatched images that could not be auto-linked:")
        for path in still_unmatched:
            print(" -", path)

    if repaired_rows:
        meta = pd.concat([meta, pd.DataFrame(repaired_rows)], ignore_index=True)

    return meta


def make_group_split(frame: pd.DataFrame, test_size: float, seed: int, required_classes: set):
    """Try deterministic group splits until both sides contain all classes."""
    for offset in range(100):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=seed + offset,
        )
        left_idx, right_idx = next(
            splitter.split(frame, frame["label"], groups=frame["group_id"])
        )
        left = frame.iloc[left_idx].copy()
        right = frame.iloc[right_idx].copy()

        if (
            set(left["label"].unique()) == required_classes
            and set(right["label"].unique()) == required_classes
        ):
            return left, right

    raise ValueError(
        "Could not create a group split containing every class. "
        "Inspect the patient/source groups and class distribution."
    )


def load_image(path, label):
    """Decode and resize image. EfficientNetB0 expects float32 pixels in [0, 255]."""
    content = tf.io.read_file(path)
    image = tf.io.decode_image(content, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    return tf.cast(image, tf.float32), label


def make_dataset(frame: pd.DataFrame, label_to_index: dict, training: bool = False):
    paths = frame["path"].astype(str).values
    labels = frame["label"].map(label_to_index).values.astype("int32")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def get_backbone_layer(model: keras.Model) -> keras.Model:
    """Locate the EfficientNetB0 backbone inside the functional model."""
    for layer in model.layers:
        if isinstance(layer, keras.Model) and "efficientnet" in layer.name.lower():
            return layer
    raise ValueError("Could not find EfficientNet backbone layer in the model.")


def save_training_curves(history1, history2, output_dir: str):
    acc1 = history1.history.get("accuracy", [])
    acc2 = history2.history.get("accuracy", [])
    val_acc1 = history1.history.get("val_accuracy", [])
    val_acc2 = history2.history.get("val_accuracy", [])

    loss1 = history1.history.get("loss", [])
    loss2 = history2.history.get("loss", [])
    val_loss1 = history1.history.get("val_loss", [])
    val_loss2 = history2.history.get("val_loss", [])

    all_acc = acc1 + acc2
    all_val_acc = val_acc1 + val_acc2
    all_loss = loss1 + loss2
    all_val_loss = val_loss1 + val_loss2
    epochs = list(range(1, len(all_acc) + 1))
    split_x = len(acc1) + 0.5

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, all_acc, label="Training accuracy")
    plt.plot(epochs, all_val_acc, label="Validation accuracy")
    if acc2:
        plt.axvline(split_x, color="gray", linestyle="--", label="Fine-tuning start")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_curve.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, all_loss, label="Training loss")
    plt.plot(epochs, all_val_loss, label="Validation loss")
    if loss2:
        plt.axvline(split_x, color="gray", linestyle="--", label="Fine-tuning start")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=200)
    plt.close()


# MAIN PIPELINE
def main():
    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPUs detected: {len(gpus)} -> {gpus if gpus else 'Running on CPU'}")

    print("Project directory:", os.path.isdir(PROJECT_DIR))
    print("Images directory:", os.path.isdir(IMAGE_DIR))
    print("Output directory:", OUTPUT_DIR)

    if not os.path.isdir(IMAGE_DIR):
        raise FileNotFoundError(f"Images folder not found: {IMAGE_DIR}")

    csv_path = resolve_csv_path(PROJECT_DIR, CSV_PATH)
    print("Metadata CSV:", csv_path)

    metadata = pd.read_csv(csv_path)
    print("Metadata rows:", len(metadata))
    print("Metadata columns:", metadata.columns.tolist())

    records = []
    print("\nImage counts by folder:")
    for class_name in sorted(os.listdir(IMAGE_DIR)):
        class_dir = os.path.join(IMAGE_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue

        count = 0
        for filename in sorted(os.listdir(class_dir)):
            if Path(filename).suffix.lower() in VALID_EXTENSIONS:
                records.append({
                    "path": os.path.join(class_dir, filename),
                    "filename": filename,
                    "label": class_name,
                    "_match_key": filename.lower(),
                })
                count += 1
        print(f"  {class_name}: {count} images")

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No valid images found in {IMAGE_DIR}.")

    class_names = sorted(df["label"].unique())
    print("\nTotal images:", len(df))
    print("Classes:", class_names)
    print("\nClass counts:\n", df["label"].value_counts())

    repaired_metadata = repair_metadata(metadata, df)
    print("\nMetadata rows after repair:", len(repaired_metadata))

    repaired_csv_path = os.path.join(OUTPUT_DIR, "metadata_repaired.csv")
    repaired_metadata.drop(columns=["_match_key"], errors="ignore").to_csv(
        repaired_csv_path, index=False, encoding="utf-8"
    )

    df = df.merge(
        repaired_metadata,
        on="_match_key",
        how="left",
        suffixes=("", "_csv"),
    )

    if "Source_Image_filename" in df.columns:
        matched = int(is_present(df["Source_Image_filename"]).sum())
        print(f"Images matched to source metadata: {matched}/{len(df)}")
    else:
        print("WARNING: 'Source_Image_filename' column is missing from metadata.")

    if "Patient_id" in df.columns and is_present(df["Patient_id"]).all():
        groups = df["Patient_id"].astype(str).str.strip()
        print("Splitting by patient ID.")
    elif "Source_Image_filename" in df.columns and is_present(df["Source_Image_filename"]).all():
        groups = (
            df["label"].astype(str).str.strip()
            + "::"
            + df["Source_Image_filename"].astype(str).str.strip().str.lower()
        )
        print("Splitting by source image.")
    else:
        raise ValueError(
            "Cannot reliably identify copied images. Check that "
            "Source_Image_filename matches the actual original filename "
            "for every copied image, or that Patient_id is complete."
        )

    df["group_id"] = groups.values
    print("Unique source groups:", df["group_id"].nunique())

    all_classes = set(class_names)
    trainval_df, test_df = make_group_split(
        df, test_size=0.20, seed=SEED, required_classes=all_classes
    )
    train_df, val_df = make_group_split(
        trainval_df, test_size=0.20, seed=SEED + 100, required_classes=all_classes
    )

    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"]))
    assert set(train_df["group_id"]).isdisjoint(set(test_df["group_id"]))
    assert set(val_df["group_id"]).isdisjoint(set(test_df["group_id"]))

    print(f"\nTrain: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Test: {len(test_df)}")
    print("\nTrain classes:\n", train_df["label"].value_counts())
    print("\nValidation classes:\n", val_df["label"].value_counts())
    print("\nTest classes:\n", test_df["label"].value_counts())

    for split_name, frame in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ]:
        frame[["path", "filename", "label", "group_id"]].to_csv(
            os.path.join(OUTPUT_DIR, f"{split_name}_split.csv"),
            index=False,
            encoding="utf-8",
        )

    label_to_index = {name: i for i, name in enumerate(class_names)}
    train_ds = make_dataset(train_df, label_to_index, training=True)
    val_ds = make_dataset(val_df, label_to_index, training=False)
    test_ds = make_dataset(test_df, label_to_index, training=False)

    y_train = train_df["label"].map(label_to_index).values
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=y_train,
    )
    class_weights = {i: float(w) for i, w in enumerate(weights)}
    print("\nClass weights:", class_weights)

    augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )

    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = augmentation(inputs)

    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    backbone.trainable = False

    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    best_path = os.path.join(OUTPUT_DIR, "skin_disnet_best.keras")
    stage2_best_path = os.path.join(OUTPUT_DIR, "skin_disnet_stage2_best.keras")

    print("\nSTAGE 1: Training classification head")
    callbacks1 = [
        keras.callbacks.ModelCheckpoint(
            best_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1
        ),
    ]

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks1,
    )
    best_stage1_loss = float(np.min(history1.history["val_loss"]))

    print("\nSTAGE 2: Fine-tuning top backbone layers")
    model = keras.models.load_model(best_path)
    backbone = get_backbone_layer(model)
    backbone.trainable = True

    for layer in backbone.layers[:-30]:
        layer.trainable = False

    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks2 = [
        keras.callbacks.ModelCheckpoint(
            stage2_best_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1
        ),
    ]

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks2,
    )

    best_stage2_loss = (
        float(np.min(history2.history["val_loss"]))
        if history2.history.get("val_loss")
        else float("inf")
    )

    if os.path.isfile(stage2_best_path) and best_stage2_loss < best_stage1_loss:
        best_val_loss = best_stage2_loss
        best_stage = "stage2_fine_tuned"
        model = keras.models.load_model(stage2_best_path)
        model.save(best_path)
    else:
        best_val_loss = best_stage1_loss
        best_stage = "stage1_head"
        model = keras.models.load_model(best_path)

    if os.path.isfile(stage2_best_path):
        os.remove(stage2_best_path)

    print(f"\nSelected best model from {best_stage} (val_loss={best_val_loss:.5f})")

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    test_accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\nTest accuracy:", round(test_accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1, 4))

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
    )
    print("\nClassification report:\n", report)

    with open(
        os.path.join(OUTPUT_DIR, "classification_report.txt"), "w", encoding="utf-8"
    ) as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues")
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    final_model_path = os.path.join(OUTPUT_DIR, "skin_disnet_final.keras")
    model.save(final_model_path)

    with open(os.path.join(OUTPUT_DIR, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_accuracy": float(test_accuracy),
                "macro_f1": float(macro_f1),
                "best_val_loss": best_val_loss,
                "best_stage": best_stage,
                "classes": class_names,
                "train_images": len(train_df),
                "validation_images": len(val_df),
                "test_images": len(test_df),
            },
            f,
            indent=2,
        )

    save_training_curves(history1, history2, OUTPUT_DIR)

    print("\nTRAINING COMPLETE")
    print("Saved best model:", best_path)
    print("Saved final model:", final_model_path)
    print("Saved reports:", OUTPUT_DIR)
    print("Do not interpret model predictions as a confirmed diagnosis.")

if __name__ == "__main__":
    main()
