import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import cv2

model = load_model('grape_disease_cnn.keras')  # Eğitilmiş modeli yükler

def process_image(img):
    img = np.array(img.convert("RGB"))  # Görüntüyü RGB formatına dönüştürür
    img = cv2.resize(img, (128, 128))  # Görüntüyü yeniden boyutlandırır
    img = img.astype('float32') / 255  # Normalizasyon uygular
    img = np.expand_dims(img, axis=0)  # Batch boyutu ekler
    return img

st.title("Grape Disease Detection - CNN")
st.write("Upload a grape leaf image to detect its disease.")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file is None:  # Görüntü yüklenmediyse
    st.stop()

img = Image.open(file)  # Görüntüyü açar
st.image(img, caption="Uploaded Image", use_container_width=True)

image = process_image(img)  # Görüntüyü modele hazırlar
prediction = model.predict(image)  # Tahmin yapar
predicted_class = np.argmax(prediction)  # En yüksek olasılıklı sınıfı seçer

class_names = ['Leaf Blight', 'ESCA', 'Black Rot', 'Healthy']

st.write(f"Prediction: {class_names[predicted_class]}")
st.write(f"Confidence: {np.max(prediction)*100:.2f}%")

# CNN ile Üzüm Hastalıklarını Tahmin Eden Model