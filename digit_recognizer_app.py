import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import cv2

# Load model
model = load_model("mnist_model.h5")

# App UI
st.set_page_config(page_title="Digit Recognizer", layout="wide")
st.title("✍️ Handwritten Digit Recognizer")
st.write("Upload an image of a single digit (0-9)")

# File uploader
uploaded_file = st.file_uploader("Choose image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    try:
        # Preprocessing function
        def preprocess_image(img):
            # Convert to grayscale and resize
            img = img.convert('L').resize((28, 28))
            img_array = np.array(img)
            
            # Automatic background detection and inversion
            if np.mean(img_array) > 127:  # If background is light
                img_array = 255 - img_array
            
            # Normalize and reshape for model
            img_array = img_array.astype('float32') / 255.0
            img_array = img_array.reshape(1, 28, 28, 1)
            return img_array

        # Display original and processed images
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            image = Image.open(uploaded_file)
            st.image(image, width=200)

        # Preprocess and display
        processed_img = preprocess_image(image)
        
        with col2:
            st.subheader("Processed Image (Model Input)")
            st.image(processed_img.reshape(28, 28), width=200)

        # Make prediction
        prediction = model.predict(processed_img)
        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction)

        # Display results
        st.subheader("Prediction Results")
        st.metric("Predicted Digit", predicted_digit)
        st.metric("Confidence", f"{confidence:.2%}")

        # Show probabilities
        st.write("Prediction Probabilities:")
        prob_data = {"Digit": range(10), "Probability": prediction[0]}
        st.bar_chart(prob_data, x="Digit", y="Probability")

    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.error("Please ensure you've uploaded a clear image of a single digit.")