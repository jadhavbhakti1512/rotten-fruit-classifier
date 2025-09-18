# evaluate.py
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Load test dataset
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'dataset/test',  # folder with test images
    image_size=(224, 224),
    batch_size=32,
    label_mode='int'
)

# Load the trained model
model = tf.keras.models.load_model('rotten_fruit_model.keras')

# Store true labels and predictions
y_true = []
y_pred = []

for images, labels in test_ds:
    preds = model.predict(images)
    preds = np.argmax(preds, axis=1)
    y_true.extend(labels.numpy())
    y_pred.extend(preds)

# Print classification metrics
print("Classes:", test_ds.class_names)
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=test_ds.class_names))

# Print confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
