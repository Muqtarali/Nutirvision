try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
except ImportError:
    from keras.models import load_model
    from keras.preprocessing import image
import numpy as np
import json
import os

# ✅ Load trained model
MODEL_PATH = os.path.join(os.getcwd(), "food_classifier.h5")
LABELS_PATH = os.path.join(os.getcwd(), "labels.json")

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please train the model first.")

model = load_model(MODEL_PATH)

def _normalize_label(name: str) -> str:
    return name.strip().replace(" ", "_").replace("-", "_").lower()

# ✅ Load class labels saved during training (fallback to defaults)
if os.path.isfile(LABELS_PATH):
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_labels = json.load(f)
    class_labels = [_normalize_label(x) for x in class_labels]
else:
    class_labels = ["biryani", "chicken", "dal", "paneer_curry", "rice", "roti", "salad"]

# ✅ Nutrition database (per 1 serving ~ 100g or average portion)
nutrition_data = {
    "biryani": {"calories": 350, "protein": 12, "carbs": 45, "fat": 10},
    "chicken": {"calories": 240, "protein": 27, "carbs": 0, "fat": 14},
    "dal": {"calories": 180, "protein": 12, "carbs": 28, "fat": 3},
    "paneer_curry": {"calories": 300, "protein": 14, "carbs": 10, "fat": 20},
    "rice": {"calories": 130, "protein": 2, "carbs": 28, "fat": 0},
    "roti": {"calories": 80, "protein": 3, "carbs": 15, "fat": 1},
    "salad": {"calories": 60, "protein": 2, "carbs": 12, "fat": 0.5}
}

def _topk(pred: np.ndarray, k: int):
    idx = np.argsort(pred)[::-1][:k]
    return [(int(i), float(pred[i])) for i in idx]

# ✅ Function to predict food and get nutrition
def predict_food(img_path, min_confidence: float = 0.5, top_k: int = 1):
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"Image file not found: {img_path}")

    # Preprocess image (MobileNetV2 expected input)
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    # Note: The trained model already includes a preprocess_input layer.
    # Passing preprocessed images here would double-preprocess and harm predictions.

    # Prediction
    pred = model.predict(img_array)
    probs = pred[0]
    pred_class = int(np.argmax(probs))
    confidence = float(np.max(probs))

    # Get class label
    predicted_food = class_labels[pred_class]

    # Get nutrition info (normalized key)
    key = _normalize_label(predicted_food)
    nutrition = nutrition_data.get(key, {"calories": None, "protein": None, "carbs": None, "fat": None})

    result = {
        "food_item": predicted_food if confidence >= min_confidence else "low_confidence",
        "confidence": round(confidence * 100, 2),
        "nutrition": nutrition,
    }

    if top_k and top_k > 1:
        top = _topk(probs, min(top_k, len(class_labels)))
        result["top_k"] = [
            {
                "label": class_labels[i],
                "confidence": round(score * 100, 2),
            }
            for i, score in top
        ]

    return result

# ✅ Example Usage
if __name__ == "__main__":
    # If no test image specified, try to auto-pick one from the dataset
    test_image = None
    dataset_root = os.path.join(os.getcwd(), "food_dataset")
    if os.path.isdir(dataset_root):
        for cls in class_labels:
            candidates = [cls, cls.replace("_", " "), cls.title(), cls.replace("_", " ").title()]
            for cand in candidates:
                folder = os.path.join(dataset_root, cand)
                if os.path.isdir(folder):
                    files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
                    if files:
                        test_image = os.path.join(folder, files[0])
                        break
            if test_image:
                break

    if not test_image:
        print("No sample image found. Please provide an image path to predict_food(img_path).")
    else:
        output = predict_food(test_image, min_confidence=0.5, top_k=3)
        print("Prediction Result:")
        print(json.dumps(output, indent=4))
