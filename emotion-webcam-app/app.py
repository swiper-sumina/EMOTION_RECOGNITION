import base64
from pathlib import Path

import cv2
import numpy as np
try:
    import tensorflow as tf
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "TensorFlow is required to run emotion detection. Install the packages "
        "from emotion-webcam-app/requirements.txt in a TensorFlow-compatible "
        "Python environment, then start the app again."
    ) from exc

from flask import Flask, render_template, request, jsonify

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
MODEL_PATH = APP_DIR / "emotion_cnn_model.h5"

app = Flask(
    __name__,
    template_folder=str(PROJECT_DIR / "templates"),
    static_folder=str(PROJECT_DIR / "static"),
)


@app.after_request
def add_live_server_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

class_names = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised"
]

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Could not load OpenCV face detector cascade.")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204

    payload = request.get_json(silent=True) or {}
    data = payload.get("image", "")

    if "," not in data:
        return jsonify({
            "error": "Missing image data"
        }), 400

    image_data = data.split(",", 1)[1]

    image_bytes = base64.b64decode(image_data)
    image_array = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({
            "error": "Invalid image data"
        }), 400

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    height, width = gray.shape
    min_face_size = max(40, min(width, height) // 8)
    faces = ()

    for min_neighbors in (4, 3):
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=min_neighbors,
            minSize=(min_face_size, min_face_size),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) > 0:
            break

    if len(faces) == 0:
        return jsonify({
            "emotion": "No face detected",
            "confidence": 0
        })

    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])

    padding_x = int(w * 0.08)
    padding_y = int(h * 0.12)
    x1 = max(0, x - padding_x)
    y1 = max(0, y - padding_y)
    x2 = min(width, x + w + padding_x)
    y2 = min(height, y + h + padding_y)

    face = gray[y1:y2, x1:x2]
    face = cv2.resize(face, (48, 48))
    face = face / 255.0
    face = np.reshape(face, (1, 48, 48, 1))

    prediction = model.predict(face, verbose=0)
    emotion = class_names[np.argmax(prediction)]
    confidence = float(np.max(prediction))

    return jsonify({
        "emotion": emotion,
        "confidence": round(confidence, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
