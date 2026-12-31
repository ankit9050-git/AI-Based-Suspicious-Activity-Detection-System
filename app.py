import os
import sys


def ensure_tfgpu_python():
    if os.name != "nt":
        return
    tfgpu_python = os.path.join(
        os.path.expanduser("~"),
        "anaconda3",
        "envs",
        "tfgpu",
        "python.exe",
    )
    if os.path.isfile(tfgpu_python):
        current_python = os.path.abspath(sys.executable)
        target_python = os.path.abspath(tfgpu_python)
        if current_python.lower() != target_python.lower():
            print("Switching to tfgpu Python:", target_python)
            os.execv(target_python, [target_python] + sys.argv)


ensure_tfgpu_python()

# Fix Windows DLL lookup for environments where zlibwapi.dll exists
# in another Python/conda environment (common during practical setups).
if os.name == "nt":
    candidate_dirs = [
        os.path.join(
            os.path.expanduser("~"),
            "anaconda3",
            "envs",
            "tfgpu",
            "Lib",
            "site-packages",
            "torch",
            "lib",
        ),
    ]
    for dll_dir in candidate_dirs:
        if os.path.isdir(dll_dir):
            os.add_dll_directory(dll_dir)

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, Response, jsonify, render_template

from app_config import IMG_SIZE, MODEL_PATH, TARGET_CLASSES

app = Flask(__name__)
model = tf.keras.models.load_model(MODEL_PATH)
mobile_link = "http://192.168.1.10:8080"
camera = cv2.VideoCapture(0)

latest_result = {"label": "Waiting...", "confidence": 0.0}
smoothed_probs = None

# Conservative thresholds to reduce false suspicious alerts on normal scenes.
SUSPICIOUS_MIN_CONFIDENCE = 72.0
NORMAL_MARGIN_MIN = 12.0
PROB_SMOOTHING_ALPHA = 0.30


def preprocess_frame(frame):
    resized = cv2.resize(frame, IMG_SIZE)
    normalized = resized.astype("float32") / 255.0
    batched = np.expand_dims(normalized, axis=0)
    return batched


def pick_stable_label(probabilities):
    normal_idx = TARGET_CLASSES.index("Normal") if "Normal" in TARGET_CLASSES else -1

    pred_idx = int(np.argmax(probabilities))
    pred_label = TARGET_CLASSES[pred_idx]
    pred_conf = float(probabilities[pred_idx]) * 100.0

    if normal_idx == -1:
        return pred_label, pred_conf

    normal_conf = float(probabilities[normal_idx]) * 100.0
    is_suspicious_pred = pred_label != "Normal"
    suspicious_is_weak = pred_conf < SUSPICIOUS_MIN_CONFIDENCE
    suspicious_close_to_normal = (pred_conf - normal_conf) < NORMAL_MARGIN_MIN

    if is_suspicious_pred and (suspicious_is_weak or suspicious_close_to_normal):
        return "Normal", normal_conf

    return pred_label, pred_conf


def generate_frames():
    global latest_result, smoothed_probs

    while True:
        success, frame = camera.read()
        
        if not success:
            break

        input_tensor = preprocess_frame(frame)
        probs = model.predict(input_tensor, verbose=0)[0].astype("float32")

        if smoothed_probs is None:
            smoothed_probs = probs
        else:
            smoothed_probs = ((1.0 - PROB_SMOOTHING_ALPHA) * smoothed_probs) + (
                PROB_SMOOTHING_ALPHA * probs
            )

        label, confidence = pick_stable_label(smoothed_probs)

        latest_result = {"label": label, "confidence": round(confidence, 2)}

        overlay_text = f"{label} ({confidence:.2f}%)"
        color = (0, 255, 0) if label == "Normal" else (0, 0, 255)
        cv2.putText(
            frame,
            overlay_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )

        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/activity")
def activity():
    return jsonify(latest_result)


if __name__ == "__main__":
    app.run(debug=True)
