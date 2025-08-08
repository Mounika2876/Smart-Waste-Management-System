import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# Set page config
st.set_page_config(page_title="Waste Classifier", layout="centered")

# Load the model
model = tf.keras.models.load_model('waste_classification_model.h5')

# Define class names based on your training directory
class_names = ['Hazardous', 'Organic', 'Plastic', 'Recyclable']  # Make sure this matches your training order

# Title
st.title("♻️ Waste Classification App")
st.write("Upload an image of waste to classify it into one of the four categories.")

# File uploader
uploaded_file = st.file_uploader("Choose a waste image...", type=["jpg", "jpeg", "png"])

# When file is uploaded
if uploaded_file is not None:
    # Display image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img = img.resize((128, 128))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Predict
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    # Display result
    st.subheader("Prediction:")
    st.success(f"The image is classified as: **{predicted_class}**")
