import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("digit_recognition_model.keras")

st.title("Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0–9)")

uploaded_file = st.file_uploader(
    "Choose an image", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    st.image(image, caption="Uploaded Image", width=150)

    # Preprocess image
    image = image.resize((28, 28))
    image_array = np.array(image)

    # Invert colors: white digit on black background
    image_array = 255 - image_array

    # Normalize
    image_array = image_array / 255.0

    # Reshape for CNN
    image_array = image_array.reshape(1, 28, 28, 1)

    # Prediction
    prediction = model.predict(image_array)
    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction)

    st.write(f"### Predicted Digit: {predicted_digit}")
    st.write(f"### Confidence: {confidence:.2f}")
