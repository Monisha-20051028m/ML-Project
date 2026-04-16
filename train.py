from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib

DATA_DIR = Path("archive/garbage_classification")
MODEL_PATH = Path("model_pipeline.joblib")
IMAGE_SIZE = (64, 64)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_images(image_dir: Path, size=IMAGE_SIZE):
    images = []
    labels = []
    class_names = []

    for class_dir in sorted(image_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        class_names.append(class_dir.name)
        for image_path in class_dir.iterdir():
            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            try:
                image = Image.open(image_path).convert("RGB")
                image = image.resize(size, Image.BILINEAR)
                array = np.asarray(image, dtype=np.float32) / 255.0
                images.append(array.ravel())
                labels.append(class_dir.name)
            except Exception as error:
                print(f"Skipping {image_path}: {error}")

    return np.array(images), np.array(labels), class_names


def main():
    print("Loading dataset from:", DATA_DIR)
    X, y, class_names = load_images(DATA_DIR)

    if len(X) == 0:
        raise SystemExit("No images found in archive/garbage_classification.")

    unique, counts = np.unique(y, return_counts=True)
    stratify = y if counts.min() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )

    print(f"Training on {len(X_train)} images...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Validation accuracy: {accuracy * 100:.1f}%")

    joblib.dump({"pipeline": pipeline, "class_names": class_names}, MODEL_PATH)
    print(f"Saved model pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
