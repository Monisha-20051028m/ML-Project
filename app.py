from pathlib import Path
from io import BytesIO
from flask import Flask, render_template, request
from PIL import Image
import numpy as np
import joblib

MODEL_FILE = Path("model_pipeline.joblib")
IMAGE_SIZE = (64, 64)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
RECYCLABLE_MAPPING = {
    "cardboard": True,
    "paper": True,
    "plastic": True,
    "clothes": True,
    "shoes": False,
    "trash": False,
    "battery": False,
    "biological": False,
}

app = Flask(__name__)

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        "Model file not found. Run train.py first to create model_pipeline.joblib."
    )

model_data = joblib.load(MODEL_FILE)
pipeline = model_data["pipeline"]
class_names = model_data["class_names"]


def preprocess_image(image_bytes: bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array.ravel().reshape(1, -1)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    details = None
    confidence = None
    recyclable = None
    message = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        if not uploaded_file or uploaded_file.filename == "":
            message = "Please choose an image file to upload."
        elif Path(uploaded_file.filename).suffix.lower() not in VALID_EXTENSIONS:
            message = "Only JPG, JPEG, PNG, and BMP files are supported."
        else:
            try:
                image_data = uploaded_file.read()
                sample = preprocess_image(image_data)
                prediction = pipeline.predict(sample)[0]
                if hasattr(pipeline, "predict_proba"):
                    probs = pipeline.predict_proba(sample)[0]
                    ranked = sorted(
                        zip(pipeline.classes_, probs), key=lambda x: x[1], reverse=True
                    )[:3]
                    details = [(label, f"{score * 100:.1f}%") for label, score in ranked]
                    confidence = f"{ranked[0][1] * 100:.1f}%"
                else:
                    confidence = "N/A"

                recyclable = RECYCLABLE_MAPPING.get(prediction, False)
            except Exception as error:
                message = f"Unable to process the image: {error}"

    return render_template(
        "index.html",
        prediction=prediction,
        details=details,
        confidence=confidence,
        recyclable=recyclable,
        message=message,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
