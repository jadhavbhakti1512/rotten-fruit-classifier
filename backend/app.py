# app.py
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Initialize FastAPI
app = FastAPI(title="Rotten Fruit Detector API")

# CORS settings (replace "*" with your React frontend URL in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
IMG_SIZE = 224
model = tf.keras.models.load_model('rotten_fruit_model.keras')  # your trained model
class_names = ['fresh', 'rotten']

# Thread pool executor for blocking model.predict
executor = ThreadPoolExecutor(max_workers=1)

# Prediction endpoint
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        # Load and preprocess image
        img = Image.open(file.file).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img)[None, ...]
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)

        # Run prediction in executor to avoid blocking
        loop = asyncio.get_event_loop()
        pred = await loop.run_in_executor(executor, lambda: model.predict(arr)[0])

        idx = int(pred.argmax())
        return {"class": class_names[idx], "confidence": float(pred[idx])}

    except Exception as e:
        return {"error": str(e)}

# Run the app
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
