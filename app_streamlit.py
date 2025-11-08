import streamlit as st
import os
from PIL import Image
from predict_food import predict_food
import numpy as np
import matplotlib.pyplot as plt

st.title("NUTIRVISION")
st.write("Upload a food image to see its predicted class and nutrition details.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "gif", "tiff", "webp"])

if uploaded_file:
    img_path = os.path.join("uploads", uploaded_file.name)
    os.makedirs("uploads", exist_ok=True)
    with open(img_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.image(Image.open(img_path), caption="Uploaded Image", use_column_width=True)
    result = predict_food(img_path, min_confidence=0.5, top_k=3)
    st.subheader("Prediction Result")
    st.write(f"**Food:** {result['food_item']}")
    st.write(f"**Confidence:** {result['confidence']}%")
    st.write(f"**Calories:** {result['nutrition']['calories']}")
    st.write(f"**Protein:** {result['nutrition']['protein']}")
    st.write(f"**Carbs:** {result['nutrition']['carbs']}")
    st.write(f"**Fat:** {result['nutrition']['fat']}")
    st.write("**Top-3 Predictions:**")
    for item in result.get('top_k', []):
        st.write(f"- {item['label']} ({item['confidence']}%)")

# --- Accuracy calculation and graph ---
def get_class_accuracy(data_dir, n_samples=10):
    class_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f)) and not f.startswith("_")]
    acc_dict = {}
    total_correct = 0
    total_tested = 0
    for cls in class_folders:
        folder = os.path.join(data_dir, cls)
        files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not files:
            acc_dict[cls] = 0.0
            continue
        np.random.shuffle(files)
        test_files = files[:min(n_samples, len(files))]
        correct = 0
        for f in test_files:
            img_path = os.path.join(folder, f)
            result = predict_food(img_path)
            pred = result['food_item'].replace(" ", "_").replace("-", "_").lower()
            true = cls.replace(" ", "_").replace("-", "_").lower()
            if pred == true:
                correct += 1
        acc_dict[cls] = round(100 * correct / len(test_files), 2)
        total_correct += correct
        total_tested += len(test_files)
    total_acc = round(100 * total_correct / total_tested, 2) if total_tested > 0 else 0.0
    return acc_dict, total_acc

st.header("Model Accuracy (Random Samples)")
data_dir = os.path.join(os.getcwd(), "food_dataset")
if os.path.isdir(data_dir):
    acc_dict, total_acc = get_class_accuracy(data_dir, n_samples=10)
    st.bar_chart(acc_dict)
    st.write(f"Per-class accuracy on random samples (n=10 per class)")
    st.subheader(f"Total Accuracy: {total_acc}%")
else:
    st.warning("Dataset not found for accuracy calculation.")
