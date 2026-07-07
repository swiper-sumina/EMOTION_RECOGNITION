from pathlib import Path

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "TensorFlow is required to train the emotion model. Install the packages "
        "from requirements.txt in a TensorFlow-compatible Python environment, "
        "then run this script again."
    ) from exc

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

train_dir = PROJECT_DIR / "train"
test_dir = PROJECT_DIR / "test"
model_path = APP_DIR / "emotion_cnn_model.h5"

img_size = (48, 48)
batch_size = 64
num_classes = 7

train_data = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=img_size,
    color_mode="grayscale",
    batch_size=batch_size,
    label_mode="categorical"
)

test_data = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=img_size,
    color_mode="grayscale",
    batch_size=batch_size,
    label_mode="categorical"
)

normalization = layers.Rescaling(1.0 / 255)

train_data = train_data.map(lambda x, y: (normalization(x), y))
test_data = test_data.map(lambda x, y: (normalization(x), y))

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
])

model = models.Sequential([
    layers.Input(shape=(48, 48, 1)),
    augmentation,

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=test_data,
    epochs=25
)

loss, accuracy = model.evaluate(test_data)
print(f"Test accuracy: {accuracy:.2f}")

model.save(model_path)
