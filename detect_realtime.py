import cv2
import numpy as np
import tensorflow as tf

from app_config import IMG_SIZE, MODEL_PATH, TARGET_CLASSES


def preprocess_frame(frame):
    resized = cv2.resize(frame, IMG_SIZE)
    normalized = resized.astype("float32") / 255.0
    batched = np.expand_dims(normalized, axis=0)
    return batched


def run_realtime_detection():
    model = tf.keras.models.load_model(MODEL_PATH)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        input_tensor = preprocess_frame(frame)
        probs = model.predict(input_tensor, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        label = TARGET_CLASSES[pred_idx]
        confidence = float(probs[pred_idx]) * 100.0

        text = f"{label} ({confidence:.2f}%)"
        color = (0, 255, 0)
        if label in ("Fighting", "Shooting"):
            color = (0, 0, 255)

        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Suspicious Activity Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_realtime_detection()
