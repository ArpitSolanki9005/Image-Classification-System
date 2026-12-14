
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Image settings
IMG_SIZE = (160, 160)
BATCH_SIZE = 8

# Read images from folders
train_data = tf.keras.utils.image_dataset_from_directory(
    "data/natural_images",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_data = tf.keras.utils.image_dataset_from_directory(
    "data/natural_images",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Get category names
class_names = train_data.class_names

print("Categories:", class_names)

# Save category names
with open("class_names.txt", "w") as f:
    f.write("\n".join(class_names))

# Preprocess images
train_data = train_data.map(
    lambda x, y: (preprocess_input(x), y)
)

val_data = val_data.map(
    lambda x, y: (preprocess_input(x), y)
)

# Load pretrained CNN
base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# Build our classification model
model = models.Sequential([
    layers.Input(shape=(160, 160, 3)),

    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),

    base_model,

    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),

    layers.Dense(len(class_names), activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
model.fit(
    train_data,
    validation_data=val_data,
    epochs=8
)

# Save trained model
model.save("image_model.keras")

print("Model training completed!")
