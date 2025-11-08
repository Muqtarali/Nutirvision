import os
import random
import json
from typing import List, Tuple

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
except ImportError:
    from keras.models import load_model
    from keras.preprocessing import image

import numpy as np

MODEL_PATH = os.path.join(os.getcwd(), "food_classifier.h5")
LABELS_PATH = os.path.join(os.getcwd(), "labels.json")
DATASET_DIR = os.path.join(os.getcwd(), "food_dataset")

assert os.path.isfile(MODEL_PATH), f"Model file not found: {MODEL_PATH}"
assert os.path.isfile(LABELS_PATH), f"Labels file not found: {LABELS_PATH}"
assert os.path.isdir(DATASET_DIR), f"Dataset folder not found: {DATASET_DIR}"

model = load_model(MODEL_PATH)
with open(LABELS_PATH, "r", encoding="utf-8") as f:
    class_labels = json.load(f)
class_labels = [x.strip().replace(" ", "_").replace("-", "_").lower() for x in class_labels]


def pick_samples(folder: str, n: int = 3) -> List[str]:
    files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not files:
        return []
    random.shuffle(files)
    return [os.path.join(folder, f) for f in files[: min(n, len(files))]]


def predict_path(img_path: str) -> Tuple[str, float, List[Tuple[str, float]]]:
    img = image.load_img(img_path, target_size=(224, 224))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    pred = model.predict(arr, verbose=0)[0]
    top = np.argsort(pred)[::-1]
    label = class_labels[int(top[0])]
    conf = float(pred[int(top[0])])
    top3 = [(class_labels[int(i)], float(pred[int(i)])) for i in top[:3]]
    return label, conf, top3


# Nutrition mapping (same as predict_food.py)
nutrition_data = {
    "biryani": {"calories": 350, "protein": 12, "carbs": 45, "fat": 10},
    "chicken": {"calories": 240, "protein": 27, "carbs": 0, "fat": 14},
    "dal": {"calories": 180, "protein": 12, "carbs": 28, "fat": 3},
    "paneer_curry": {"calories": 300, "protein": 14, "carbs": 10, "fat": 20},
    "rice": {"calories": 130, "protein": 2, "carbs": 28, "fat": 0},
    "roti": {"calories": 80, "protein": 3, "carbs": 15, "fat": 1},
    "salad": {"calories": 60, "protein": 2, "carbs": 12, "fat": 0.5}
}

def main():
    results = {}
    for folder_name in os.listdir(DATASET_DIR):
        # normalize folder name to label format used in labels.json
        if folder_name == "_quarantine":
            continue
        true_label = folder_name.strip().replace(" ", "_").replace("-", "_").lower()
        folder = os.path.join(DATASET_DIR, folder_name)
        if not os.path.isdir(folder):
            continue
        samples = pick_samples(folder, n=3)
        if not samples:
            print(f"No images found in: {folder}")
            continue
        print(f"\nClass: {true_label} (testing {len(samples)} images)")
        correct = 0
        rows = []
        for p in samples:
            try:
                pred, conf, top3 = predict_path(p)
            except Exception as e:
                print(f"  - {os.path.basename(p)} -> SKIPPED ({e})")
                continue
            is_ok = pred == true_label
            correct += 1 if is_ok else 0
            # Nutrition info for predicted class
            nut = nutrition_data.get(pred, {"calories": None, "protein": None, "carbs": None, "fat": None})
            print(f"  - {os.path.basename(p)} -> {pred} ({conf*100:.1f}%) | top3: {[ (l, round(c*100,1)) for l,c in top3 ]}")
            print(f"      Nutrition: calories={nut['calories']}, protein={nut['protein']}, carbs={nut['carbs']}, fat={nut['fat']}")
            rows.append({"file": os.path.basename(p), "pred": pred, "conf": round(conf*100,2), "ok": is_ok, "top3": [(l, round(c*100,1)) for l,c in top3], "nutrition": nut})
        acc = round((correct / len(samples)) * 100, 2) if samples else 0.0
        results[true_label] = {"tested": len(samples), "correct": correct, "acc": acc, "rows": rows}

    print("\nSummary:")
    for lbl, s in results.items():
        print(f"  {lbl}: {s['correct']}/{s['tested']} correct ({s['acc']}%)")


if __name__ == "__main__":
    main()
