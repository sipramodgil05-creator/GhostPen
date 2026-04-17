import os
import json
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque, Counter

# --- Paths ---
MODEL_PATH = os.path.join("GHOSTPEN", "Models", "trained_model.h5")
LABELS_PATH = os.path.join("GHOSTPEN", "Models", "labels.json")

# --- Config ---
MAX_SEQ_LEN = 100
MIN_SEQ_LEN = 20
CONFIDENCE_THRESHOLD = 0.7
SMOOTHING_WINDOW = 10

# --- Load model ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Trained model not found at {MODEL_PATH}")
model = load_model(MODEL_PATH)

# --- Load label map ---
if not os.path.exists(LABELS_PATH):
    raise FileNotFoundError(f"❌ Label map not found at {LABELS_PATH}")
with open(LABELS_PATH, "r") as f:
    label_map = json.load(f)
labels = [label for label, _ in sorted(label_map.items(), key=lambda x: x[1])]

# --- MediaPipe setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --- Normalize coordinates ---
def normalize_landmarks(landmarks):
    landmarks = np.array(landmarks)
    landmarks -= np.mean(landmarks, axis=0)
    landmarks /= np.max(np.linalg.norm(landmarks, axis=1)) + 1e-6
    return landmarks.flatten()

# --- Format sequence ---
def prepare_sequence(sequence, max_len=MAX_SEQ_LEN):
    padded = sequence.copy()
    while len(padded) < max_len:
        padded.insert(0, padded[0])
    padded = np.array(padded[-max_len:])
    return padded.reshape(1, max_len, -1).astype(np.float32)

# --- Most common label ---
def most_common_label(predictions):
    if not predictions:
        return "No Gesture"
    counter = Counter(predictions)
    return counter.most_common(1)[0][0]

# --- Main Prediction ---
def main():
    cap = cv2.VideoCapture(0)
    sequence = []
    prediction_history = deque(maxlen=SMOOTHING_WINDOW)

    last_shown = "No Gesture"
    trigger_active = False
    display_counter = 0
    display_duration = 20  # frames to show the recognized gesture

    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7) as hands:
        print("🖐️ Show gesture to recognize. Press 'q' to quit.\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            label_display = "No Gesture"

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                coords = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                coords = normalize_landmarks(coords)
                sequence.append(coords)

                if len(sequence) > MAX_SEQ_LEN:
                    sequence.pop(0)

                if len(sequence) >= MIN_SEQ_LEN:
                    input_tensor = prepare_sequence(sequence)
                    pred = model.predict(input_tensor, verbose=0)[0]
                    conf = float(np.max(pred))
                    pred_index = int(np.argmax(pred))
                    label = labels[pred_index]

                    if label != "neutral" and conf >= CONFIDENCE_THRESHOLD:
                        prediction_history.append(label)
                    else:
                        prediction_history.append("No Gesture")
                else:
                    prediction_history.append("No Gesture")

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            else:
                sequence.clear()
                prediction_history.append("No Gesture")

            # Check for a consistent new prediction
            common_label = most_common_label(prediction_history)

            if not trigger_active and common_label != "No Gesture":
                trigger_active = True
                last_shown = common_label
                display_counter = display_duration
                sequence.clear()  # reset buffer after prediction

            if trigger_active:
                label_display = last_shown
                display_counter -= 1
                if display_counter <= 0:
                    trigger_active = False
                    last_shown = "No Gesture"
                    prediction_history.clear()
            else:
                label_display = "No Gesture"

            # Show result
            cv2.putText(
                frame,
                label_display,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0) if label_display != "No Gesture" else (150, 150, 150),
                2
            )

            cv2.imshow("GhostPen - Real-Time Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("👋 Exiting...")
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
