# train.py
import tensorflow as tf
from tensorflow.keras import layers
import os

# -----------------------------
# 1) Settings
# -----------------------------
IMG_SIZE = 224
BATCH = 32
DATA_DIR = 'dataset/train'  # validation will be dataset/val

# -----------------------------
# 2) Load datasets
# -----------------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'dataset/train',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    label_mode='int'
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'dataset/val',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    label_mode='int'
)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# -----------------------------
# 3) Data augmentation
# -----------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.08),
])

# -----------------------------
# 4) Build model (Transfer Learning)
# -----------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # freeze base model

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(2, activation='softmax')(x)  # 2 classes: fresh & rotten

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# 5) Train model
# -----------------------------
callbacks = [
    tf.keras.callbacks.ModelCheckpoint('best_rotten_model.h5', save_best_only=True),
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks
)

# -----------------------------
# 6) Save final model
# -----------------------------
model.save('rotten_fruit_model.keras')
print("Training complete. Model saved as 'rotten_fruit_model.h5'")
