# predict.py
import tensorflow as tf
import numpy as np
from PIL import Image

IMG_SIZE = 224

# Load the saved model (use .keras format to avoid HDF5 errors)
model = tf.keras.models.load_model('rotten_fruit_model.keras')

# Make prediction for a single image
def predict_image(path):
    # Open image, convert to RGB, resize
    img = Image.open(path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    
    # Convert to array and add batch dimension
    arr = np.array(img)[None, ...]
    
    # Preprocess input for MobileNetV2
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    
    # Predict
    pred = model.predict(arr)[0]
    idx = np.argmax(pred)
    
    # Classes (check order matches train_ds.class_names)
    classes = ['fresh', 'rotten']
    
    return classes[idx], float(pred[idx])

# Example usage
if __name__ == "__main__":
    path = r'C:\Users\gait\Desktop\Bhakti\Projects\rotten_fruit_project\dataset\test\rotten\rotten_strawberry_7.jpg'
    label, confidence = predict_image(path)
    print(f"Prediction: {label}  (confidence {confidence:.2f})")
