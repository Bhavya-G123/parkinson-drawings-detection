
import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

MODEL_NAME = "ResNet50"
CLASSES = ["healthy", "parkinson"]
WEIGHTS = os.path.join(os.path.dirname(__file__), "best_model.weights.h5")


def build_cnn():
    m = keras.Sequential([layers.Input((224, 224, 3)), layers.Rescaling(1 / 255)])
    for f in [32, 64, 128]:
        m.add(layers.Conv2D(f, 3, activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D(2))
    m.add(layers.Flatten())
    m.add(layers.Dropout(0.5))
    m.add(layers.Dense(64, activation="relu"))
    m.add(layers.Dense(1, activation="sigmoid"))
    return m


def build_transfer(name):
    from tensorflow.keras.applications import VGG16, ResNet50
    from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_pre
    from tensorflow.keras.applications.resnet50 import preprocess_input as res_pre
    ctor, pre = (VGG16, vgg_pre) if name == "VGG16" else (ResNet50, res_pre)
    base = ctor(weights=None, include_top=False, input_shape=(224, 224, 3))
    inp = layers.Input((224, 224, 3))
    x = layers.Lambda(pre)(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out)


@st.cache_resource
def load_model():
    model = build_cnn() if MODEL_NAME == "CNN" else build_transfer(MODEL_NAME)
    model.load_weights(WEIGHTS)
    return model


st.set_page_config(page_title="Parkinson's Drawing Detection", page_icon="🧠")
st.title("Parkinson's Detection from Hand Drawings")
st.write(f"Upload a spiral or wave drawing. Model: **{MODEL_NAME}**")

file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
if file is not None:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded drawing", use_container_width=True)
    x = np.asarray(img.resize((224, 224)), dtype=np.float32)[None]
    prob = float(load_model().predict(x, verbose=0)[0][0])
    label = CLASSES[int(prob >= 0.5)]
    conf = prob if prob >= 0.5 else 1 - prob
    if label == "parkinson":
        st.error(f"Prediction: **Parkinson** ({conf:.1%} confidence)")
    else:
        st.success(f"Prediction: **Healthy** ({conf:.1%} confidence)")
    st.progress(prob, text=f"Parkinson probability: {prob:.1%}")

st.caption("Educational project only. This is not a medical diagnostic tool.")
