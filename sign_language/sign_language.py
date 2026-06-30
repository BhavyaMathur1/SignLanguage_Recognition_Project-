"""
Real-Time Sign Language Recognition
=====================================
Project 7 — ElevateLabs SIP
Tools: Python, OpenCV, MediaPipe, TensorFlow/Keras
Objective: Convert hand gestures (A-Z) to text in real-time
"""

import cv2
import numpy as np
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential, load_model # type: ignore
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # type: ignore
import mediapipe as mp
import joblib
import json

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("dataset", exist_ok=True)

# ── Labels (A-Z or custom signs) ─────────────────────────
LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES = len(LABELS)
SEQUENCE_LENGTH = 30       # frames per gesture sample
NUM_LANDMARKS = 21 * 3    # 21 hand landmarks × (x, y, z)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ─────────────────────────────────────────────
# 1. EXTRACT LANDMARKS FROM FRAME
# ─────────────────────────────────────────────
def extract_landmarks(frame, hands_model):
    """Extract 21 hand landmark coordinates from a frame."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_model.process(frame_rgb)

    landmarks = np.zeros(NUM_LANDMARKS)
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        for i, lm in enumerate(hand.landmark):
            landmarks[i*3]     = lm.x
            landmarks[i*3 + 1] = lm.y
            landmarks[i*3 + 2] = lm.z
    return landmarks, results


# ─────────────────────────────────────────────
# 2. COLLECT DATASET (Webcam)
# ─────────────────────────────────────────────
def collect_dataset(samples_per_class=100):
    """
    Collect hand gesture data from webcam.
    Press SPACE to start recording each gesture.
    """
    print("\n[DATA COLLECTION MODE]")
    print("Press SPACE to start recording for each letter.")
    print("Press Q to quit at any time.\n")

    cap = cv2.VideoCapture(0)
    X, y = [], []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7
    ) as hands:

        for label_idx, label in enumerate(LABELS):
            print(f"  Preparing for gesture: {label} ({label_idx+1}/{NUM_CLASSES})")
            collected = 0

            while collected < samples_per_class:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                landmarks, results = extract_landmarks(frame, hands)

                if results.multi_hand_landmarks:
                    for hl in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hl,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style()
                        )

                cv2.putText(frame, f"Sign: {label} | Collected: {collected}/{samples_per_class}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, "Press SPACE to capture | Q to quit",
                            (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
                cv2.imshow("Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord(' ') and np.any(landmarks):
                    X.append(landmarks)
                    y.append(label_idx)
                    collected += 1
                    print(f"    Captured {collected}/{samples_per_class} for '{label}'")
                elif key == ord('q'):
                    break

    cap.release()
    cv2.destroyAllWindows()

    X = np.array(X)
    y = np.array(y)
    np.save("dataset/X.npy", X)
    np.save("dataset/y.npy", y)
    print(f"\n✅ Dataset saved: {X.shape[0]} samples across {NUM_CLASSES} classes")
    return X, y


# ─────────────────────────────────────────────
# 3. LOAD DATASET
# ─────────────────────────────────────────────
def load_dataset():
    """Load saved dataset or generate a synthetic one for testing."""
    x_path = "dataset/X.npy"
    y_path = "dataset/y.npy"

    if os.path.exists(x_path) and os.path.exists(y_path):
        X = np.load(x_path)
        y = np.load(y_path)
        print(f"[1/5] Loaded dataset: {X.shape[0]} samples, {NUM_CLASSES} classes")
    else:
        print("[1/5] No dataset found. Generating synthetic data for demo...")
        print("      → Run collect_dataset() to record real gestures via webcam.")
        np.random.seed(42)
        X = np.random.randn(NUM_CLASSES * 100, NUM_LANDMARKS).astype(np.float32)
        y = np.repeat(np.arange(NUM_CLASSES), 100)
        np.save(x_path, X)
        np.save(y_path, y)
        print(f"      Synthetic dataset: {X.shape}")

    return X, y


# ─────────────────────────────────────────────
# 4. BUILD MODEL
# ─────────────────────────────────────────────
def build_model(input_dim, num_classes):
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),

        Dense(64, activation='relu'),
        Dropout(0.2),

        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ─────────────────────────────────────────────
# 5. TRAIN MODEL
# ─────────────────────────────────────────────
def train_model(X, y):
    print("\n[2/5] Preprocessing...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_train_cat = to_categorical(y_train, NUM_CLASSES)
    y_test_cat  = to_categorical(y_test,  NUM_CLASSES)

    print(f"      Train: {X_train.shape} | Test: {X_test.shape}")

    print("\n[3/5] Building & Training Model...")
    model = build_model(X.shape[1], NUM_CLASSES)
    model.summary()

    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True, monitor='val_accuracy'),
        ModelCheckpoint("models/best_model.keras", save_best_only=True, monitor='val_accuracy')
    ]

    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_test, y_test_cat),
        epochs=80,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    print("\n[4/5] Evaluating Model...")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    print(classification_report(y_test, y_pred, target_names=LABELS))

    model.save("models/sign_language_model.keras")
    np.save("models/labels.npy", np.array(LABELS))
    print("✅ Model saved to models/")

    return model, history, X_test, y_test, y_pred


# ─────────────────────────────────────────────
# 6. VISUALIZE RESULTS
# ─────────────────────────────────────────────
def visualize_results(history, y_test, y_pred):
    print("\n[5/5] Generating plots...")
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # Training curves
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', color='steelblue')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', color='darkorchid')
    axes[0].set_title("Model Accuracy Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history['loss'], label='Train Loss', color='steelblue')
    axes[1].plot(history.history['val_loss'], label='Val Loss', color='crimson')
    axes[1].set_title("Model Loss Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    # Confusion Matrix (subset for readability)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=axes[2],
                xticklabels=LABELS, yticklabels=LABELS)
    axes[2].set_title("Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")
    axes[2].tick_params(axis='both', labelsize=7)

    plt.tight_layout()
    plt.savefig("outputs/training_results.png", dpi=150)
    plt.close()
    print("      Plots saved to outputs/training_results.png")


# ─────────────────────────────────────────────
# 7. REAL-TIME PREDICTION (Webcam)
# ─────────────────────────────────────────────
def realtime_predict():
    """Run real-time sign language recognition via webcam."""
    model_path = "models/sign_language_model.keras"
    if not os.path.exists(model_path):
        print("❌ Model not found. Run training first.")
        return

    model = load_model(model_path)
    labels = np.load("models/labels.npy")

    cap = cv2.VideoCapture(0)
    word_buffer = ""
    last_letter = ""
    last_time = time.time()
    CONFIDENCE_THRESHOLD = 0.80

    print("\n[REAL-TIME MODE] Press Q to quit | SPACE to add space | BACKSPACE to delete")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            landmarks, results = extract_landmarks(frame, hands)

            prediction_text = "No hand detected"
            confidence = 0.0

            if results.multi_hand_landmarks:
                for hl in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hl,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )

                pred = model.predict(landmarks.reshape(1, -1), verbose=0)[0]
                confidence = np.max(pred)
                letter = labels[np.argmax(pred)]

                if confidence > CONFIDENCE_THRESHOLD:
                    prediction_text = f"{letter}  ({confidence*100:.1f}%)"
                    now = time.time()
                    if letter != last_letter and (now - last_time) > 1.0:
                        word_buffer += letter
                        last_letter = letter
                        last_time = now
                else:
                    prediction_text = f"? ({confidence*100:.1f}%)"
                    last_letter = ""

            # UI overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 40), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            cv2.putText(frame, f"Sign: {prediction_text}",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 150), 2)
            cv2.putText(frame, f"Word: {word_buffer}",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, "Q=Quit  SPACE=Space  BKSP=Delete",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            # Confidence bar
            bar_w = int((w - 20) * confidence)
            cv2.rectangle(frame, (10, h - 35), (w - 10, h - 20), (50, 50, 50), -1)
            color = (0, 200, 100) if confidence > CONFIDENCE_THRESHOLD else (0, 100, 200)
            cv2.rectangle(frame, (10, h - 35), (10 + bar_w, h - 20), color, -1)

            cv2.imshow("Sign Language Recognition — ElevateLabs SIP", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                word_buffer += " "
            elif key == 8:  # Backspace
                word_buffer = word_buffer[:-1]

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinal text: {word_buffer}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Sign Language Recognition — ElevateLabs SIP")
    print("=" * 55)
    print("\nOptions:")
    print("  1. Train model (uses saved dataset or synthetic data)")
    print("  2. Collect dataset via webcam")
    print("  3. Run real-time prediction")

    choice = input("\nEnter choice (1/2/3): ").strip()

    if choice == "1":
        X, y = load_dataset()
        model, history, X_test, y_test, y_pred = train_model(X, y)
        visualize_results(history, y_test, y_pred)
        print("\n✅ Training complete! Run option 3 for real-time demo.")

    elif choice == "2":
        collect_dataset(samples_per_class=100)

    elif choice == "3":
        realtime_predict()

    else:
        print("Invalid choice.")
