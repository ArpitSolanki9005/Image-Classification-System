
import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

# Page settings
st.set_page_config(page_title="AI Image Classifier", page_icon="📷")

st.title("📷 AI Image Classification")
st.write("Capture an image using your browser camera and let AI predict it!")

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("image_model.keras")

model = load_model()

# Load class names
with open("class_names.txt", "r") as f:
    class_names = f.read().splitlines()

# Browser camera
photo = st.camera_input("Take a picture")

if photo is not None:
    image = Image.open(photo).convert("RGB")
    st.image(image, caption="Captured Image", use_container_width=True)

    # Preprocess image
    image = image.resize((160, 160))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    # Predict
    predictions = model.predict(image_array)
    predicted_index = np.argmax(predictions[0])

    predicted_class = class_names[predicted_index]
    confidence = predictions[0][predicted_index] * 100

    st.success(f"Prediction: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}%")
