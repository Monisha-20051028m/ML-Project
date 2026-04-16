# Garbage Image Classifier

A simple image classification app that trains on the `archive/garbage_classification` dataset and exposes a front-end upload form.

## Files
- `train.py`: loads images, trains a Random Forest classifier, and saves the model.
- `app.py`: serves a Flask web page that lets users upload an image and receive a garbage category.
- `templates/index.html`: the upload form and result page.
- `requirements.txt`: Python dependencies.

## Usage
1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python train.py
   ```
3. Run the web app:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5000` in your browser and upload an image.

## Notes
- The model expects images in `archive/garbage_classification/<class_name>/...`.
- Training uses a small image size (64x64) and a Random Forest to keep the pipeline simple and fast.
