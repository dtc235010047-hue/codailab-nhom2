from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ket_qua"
OUT.mkdir(exist_ok=True)

# Tìm dataset, hỗ trợ trường hợp giải nén lồng thư mục.
candidates = [
    p.parent
    for p in ROOT.glob("Dataset_CayCon_AnhRo/**/class_names.json")
    if all((p.parent / s).is_dir()
           for s in ["train", "validation", "test"])
]

if len(candidates) != 1:
    raise RuntimeError(
        "Không tìm thấy đúng một dataset. Kiểm tra thư mục "
        "Dataset_CayCon_AnhRo có train, validation, test "
        "và class_names.json."
    )

DATA = candidates[0]
classes = json.loads(
    (DATA / "class_names.json").read_text(encoding="utf-8")
)

tf.keras.utils.set_random_seed(42)
print("Dataset:", DATA)
print("Số loài:", len(classes))

def load_data(split):
    return tf.keras.utils.image_dataset_from_directory(
        str(DATA / split),
        class_names=classes,
        label_mode="int",
        image_size=(224, 224),
        batch_size=16,
        shuffle=(split == "train"),
        seed=42,
    )

train_ds = load_data("train")
val_ds = load_data("validation")
test_ds = load_data("test")

# Tải phần nền đã học trên ImageNet.
base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

# Các lớp tăng cường chỉ hoạt động khi huấn luyện.
x = tf.keras.layers.RandomFlip("horizontal_and_vertical")(inputs)
x = tf.keras.layers.RandomRotation(0.1)(x)

# Chuẩn hóa một lần từ 0..255 sang -1..1.
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(
    len(classes), activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(OUT / "model.keras"),
        monitor="val_loss",
        save_best_only=True,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
    ),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks,
)

# Lưu danh sách nhãn và lịch sử học.
(OUT / "class_names.json").write_text(
    json.dumps(classes, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

pd.DataFrame(history.history).to_csv(
    OUT / "lich_su_huan_luyen.csv", index=False
)

# Biểu đồ Accuracy và Loss.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs = range(1, len(history.history["loss"]) + 1)

for ax, key, title in [
    (axes[0], "accuracy", "Accuracy"),
    (axes[1], "loss", "Loss"),
]:
    ax.plot(epochs, history.history[key], label="Train")
    ax.plot(epochs, history.history["val_" + key], label="Validation")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.legend()

fig.tight_layout()
fig.savefig(OUT / "duong_cong_hoc.png", dpi=150)
plt.close(fig)

# Nạp checkpoint tốt nhất theo validation loss.
best = tf.keras.models.load_model(OUT / "model.keras")
y_true, y_pred = [], []

for images, labels in test_ds:
    scores = best(images, training=False).numpy()
    y_true.extend(labels.numpy().tolist())
    y_pred.extend(np.argmax(scores, axis=1).tolist())

metrics = {
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "macro_f1": float(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    ),
    "test_images": len(y_true),
    "epochs_completed": len(history.history["loss"]),
    "dataset": str(DATA),
    "split_note": "Chia tam; chua xac minh doc lap theo ca the cay",
}

(OUT / "metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0,
)
pd.DataFrame(report).transpose().to_csv(
    OUT / "danh_gia_tung_loai.csv",
    encoding="utf-8-sig",
)

cm = confusion_matrix(
    y_true, y_pred, labels=list(range(len(classes)))
)
fig, ax = plt.subplots(figsize=(12, 10))
ConfusionMatrixDisplay(cm, display_labels=classes).plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False,
)
fig.tight_layout()
fig.savefig(OUT / "ma_tran_nham_lan.png", dpi=150)
plt.close(fig)

print("\n========== HOÀN THÀNH ==========")
print(f"Test Accuracy: {metrics['accuracy']:.2%}")
print(f"Test Macro F1: {metrics['macro_f1']:.4f}")
print("Mô hình:", OUT / "model.keras")
print("Các kết quả:", OUT)