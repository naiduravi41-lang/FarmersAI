
import os
import json
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =====================================
# 1. PROJECT SETTINGS
# =====================================

DATASET_PATH = r"C:\Farmer_AI\dataset"
MODEL_PATH = r"C:\Farmer_AI\model"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 123

os.makedirs(MODEL_PATH, exist_ok=True)

print("FarmersAI training started!")

# =====================================
# 2. CHECK DATASET
# =====================================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("Dataset folder not found!")

class_names = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

num_classes = len(class_names)

print("Total disease classes:", num_classes)

if num_classes < 2:
    raise ValueError("At least two classes are required.")

# =====================================
# 3. LOAD TRAINING DATA
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# =====================================
# 4. LOAD VALIDATION DATA
# =====================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# Confirm class order
class_names = train_ds.class_names

print("\nDisease categories:")

for index, name in enumerate(class_names):
    print(index, name)

# Save class names
with open(
    os.path.join(MODEL_PATH, "class_names.json"),
    "w"
) as file:
    json.dump(class_names, file, indent=4)

# =====================================
# 5. CALCULATE CLASS WEIGHTS
# =====================================

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")

class_counts = {}

for class_name in class_names:

    folder_path = os.path.join(DATASET_PATH, class_name)

    count = sum(
        1 for filename in os.listdir(folder_path)
        if filename.lower().endswith(valid_extensions)
    )

    class_counts[class_name] = count

total_images = sum(class_counts.values())

class_weights = {}

print("\nClass distribution:")

for index, class_name in enumerate(class_names):

    count = class_counts[class_name]

    if count == 0:
        raise ValueError("Empty category: " + class_name)

    weight = total_images / (num_classes * count)

    class_weights[index] = weight

    print(
        f"{class_name}: {count} images | "
        f"Weight: {weight:.3f}"
    )

# =====================================
# 6. IMAGE AUGMENTATION
# =====================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# =====================================
# 7. LOAD MOBILENETV2
# =====================================

print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# =====================================
# 8. BUILD AI MODEL
# =====================================

inputs = layers.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# =====================================
# 9. COMPILE MODEL
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 10. TRAINING CALLBACKS
# =====================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        filepath=os.path.join(
            MODEL_PATH,
            "best_plant_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True
    )
]

# =====================================
# 11. TRAIN THE MODEL
# =====================================

print("\nStarting AI model training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# 12. SAVE FINAL MODEL
# =====================================

model.save(
    os.path.join(MODEL_PATH, "plant_model.keras")
)

print("\n================================")
print("FARMERSAI TRAINING COMPLETED!")
print("================================")

print("Classes:", num_classes)
print("Model saved successfully!")
print("Location:", MODEL_PATH)
