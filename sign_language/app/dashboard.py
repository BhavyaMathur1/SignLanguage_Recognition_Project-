"""
Streamlit Dashboard — Real-Time Sign Language Recognition
Run with: streamlit run app/dashboard.py
"""

import streamlit as st
import numpy as np
import os
import cv2
import time
from PIL import Image
import mediapipe as mp # type: ignore

st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #0d0d1a; color: white; }
    .prediction-box {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border-radius: 16px; padding: 28px; text-align: center;
        border: 2px solid #6d28d9; margin: 10px 0;
    }
    .letter-display {
        font-size: 80px; font-weight: bold;
        color: #a78bfa; line-height: 1;
    }
    .confidence-text { font-size: 18px; color: #c4b5fd; margin-top: 8px; }
    .word-box {
        background: #1a1a2e; border-radius: 12px; padding: 16px;
        border: 1px solid #4c1d95; font-size: 24px;
        color: #fbbf24; text-align: center; letter-spacing: 3px;
    }
    .info-card {
        background: #111827; border-radius: 10px; padding: 14px;
        border-left: 4px solid #7c3aed; margin: 6px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── MediaPipe Setup ───────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_LANDMARKS = 21 * 3

# ── Load Model ────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        import tensorflow.keras.models # type: ignore
        model = tensorflow.keras.models.load_model("models/sign_language_model.keras")
        return model
    except Exception:
        return None

model = load_model()

# ── Header ────────────────────────────────────────────────
st.markdown("## 🤟 Real-Time Sign Language Recognition")
st.markdown("*ElevateLabs SIP Project 7 — MediaPipe + TensorFlow/Keras*")
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.markdown("### 🛠️ Navigation")
page = st.sidebar.radio("Go to", ["📷 Live Recognition", "🖼️ Image Prediction", "📊 Model Info", "📖 ASL Reference"])

# ═════════════════════════════════════════════════════════
# PAGE 1: LIVE RECOGNITION
# ═════════════════════════════════════════════════════════
if page == "📷 Live Recognition":
    st.markdown("### 📷 Live Webcam Sign Recognition")

    if model is None:
        st.warning("⚠️ Model not trained yet. Run `python sign_language.py` → Option 1 to train first.")
        st.info("For now, explore the other pages or check the ASL Reference.")
    else:
        col1, col2 = st.columns([2, 1])

        with col2:
            st.markdown("#### Controls")
            run = st.toggle("▶️ Start Camera", value=False)
            if st.button("🗑️ Clear Word Buffer"):
                st.session_state["word_buffer"] = ""
            st.markdown("---")
            st.markdown("#### Live Output")
            letter_placeholder = st.empty()
            confidence_placeholder = st.empty()
            word_placeholder = st.empty()

        with col1:
            frame_placeholder = st.empty()

        if "word_buffer" not in st.session_state:
            st.session_state["word_buffer"] = ""

        if run:
            cap = cv2.VideoCapture(0)
            last_letter = ""
            last_time = time.time()
            THRESHOLD = 0.80

            with mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.7
            ) as hands:
                while run:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.flip(frame, 1)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(frame_rgb)

                    landmarks = np.zeros(NUM_LANDMARKS)
                    letter = "—"
                    confidence = 0.0

                    if results.multi_hand_landmarks:
                        for hl in results.multi_hand_landmarks:
                            mp_drawing.draw_landmarks(
                                frame_rgb, hl,
                                mp_hands.HAND_CONNECTIONS,
                                mp_drawing_styles.get_default_hand_landmarks_style(),
                                mp_drawing_styles.get_default_hand_connections_style()
                            )
                            for i, lm in enumerate(hl.landmark):
                                landmarks[i*3] = lm.x
                                landmarks[i*3+1] = lm.y
                                landmarks[i*3+2] = lm.z

                        pred = model.predict(landmarks.reshape(1, -1), verbose=0)[0]
                        confidence = float(np.max(pred))
                        letter = LABELS[np.argmax(pred)]

                        now = time.time()
                        if confidence > THRESHOLD and letter != last_letter and (now - last_time) > 1.2:
                            st.session_state["word_buffer"] += letter
                            last_letter = letter
                            last_time = now
                        elif confidence <= THRESHOLD:
                            last_letter = ""

                    frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

                    color = "🟢" if confidence > THRESHOLD else "🔴"
                    letter_placeholder.markdown(f'<div class="prediction-box"><div class="letter-display">{letter}</div></div>', unsafe_allow_html=True)
                    confidence_placeholder.markdown(f"{color} Confidence: **{confidence*100:.1f}%**")
                    word_placeholder.markdown(f'<div class="word-box">{st.session_state["word_buffer"] or "..."}</div>', unsafe_allow_html=True)

            cap.release()

# ═════════════════════════════════════════════════════════
# PAGE 2: IMAGE PREDICTION
# ═════════════════════════════════════════════════════════
elif page == "🖼️ Image Prediction":
    st.markdown("### 🖼️ Upload Image for Sign Prediction")

    uploaded = st.file_uploader("Upload a hand gesture image", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        img_array = np.array(image)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)

        with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
            results = hands.process(img_array)

            landmarks = np.zeros(NUM_LANDMARKS)
            hand_detected = False

            if results.multi_hand_landmarks:
                hand_detected = True
                for hl in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        img_array, hl, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
                    for i, lm in enumerate(hl.landmark):
                        landmarks[i*3] = lm.x
                        landmarks[i*3+1] = lm.y
                        landmarks[i*3+2] = lm.z

        with col1:
            st.image(img_array, caption="Uploaded Image with Landmarks", use_column_width=True)

        with col2:
            if not hand_detected:
                st.error("❌ No hand detected in this image. Try a clearer photo.")
            elif model is None:
                st.warning("⚠️ Model not loaded. Train the model first.")
            else:
                pred = model.predict(landmarks.reshape(1, -1), verbose=0)[0]
                top3_idx = np.argsort(pred)[::-1][:3]

                st.markdown("#### 🎯 Prediction Results")
                st.markdown(f'<div class="prediction-box"><div class="letter-display">{LABELS[top3_idx[0]]}</div><div class="confidence-text">Confidence: {pred[top3_idx[0]]*100:.1f}%</div></div>', unsafe_allow_html=True)

                st.markdown("#### Top 3 Predictions")
                for idx in top3_idx:
                    bar = int(pred[idx] * 100)
                    st.markdown(f"**{LABELS[idx]}** — {pred[idx]*100:.1f}%")
                    st.progress(float(pred[idx]))

# ═════════════════════════════════════════════════════════
# PAGE 3: MODEL INFO
# ═════════════════════════════════════════════════════════
elif page == "📊 Model Info":
    st.markdown("### 📊 Model Architecture & Results")

    st.markdown("""
    <div class="info-card">
    <b>Architecture:</b> Dense Neural Network on MediaPipe Hand Landmarks<br>
    Input → Dense(256) → BN → Dropout → Dense(128) → BN → Dropout → Dense(64) → Softmax(26)
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Input Features", "63 (21 × xyz)")
    col2.metric("Classes", "26 (A–Z)")
    col3.metric("Framework", "TensorFlow/Keras")
    col4.metric("Hand Tracking", "MediaPipe")

    if os.path.exists("outputs/training_results.png"):
        st.image("outputs/training_results.png", use_column_width=True,
                 caption="Training Accuracy / Loss / Confusion Matrix")
    else:
        st.info("Train the model first to see evaluation plots here.")

# ═════════════════════════════════════════════════════════
# PAGE 4: ASL REFERENCE
# ═════════════════════════════════════════════════════════
elif page == "📖 ASL Reference":
    st.markdown("### 📖 American Sign Language (ASL) — A to Z Reference")
    st.info("Use these hand shapes when collecting your dataset or testing predictions.")

    asl_descriptions = {
        "A": "Fist with thumb resting on the side", "B": "Four fingers up, thumb folded",
        "C": "Curved hand like holding a ball", "D": "Index up, others curve to thumb",
        "E": "All fingers bent down to thumb", "F": "Index & thumb circle, others up",
        "G": "Index & thumb point sideways", "H": "Index & middle point sideways",
        "I": "Pinky up, fist", "J": "Pinky up, draw J in air",
        "K": "Index & middle up, thumb between", "L": "L shape — index up, thumb out",
        "M": "Three fingers fold over thumb", "N": "Two fingers fold over thumb",
        "O": "All fingers & thumb form O", "P": "Like K but pointing down",
        "Q": "Like G but pointing down", "R": "Index & middle crossed",
        "S": "Fist with thumb over fingers", "T": "Thumb between index & middle",
        "U": "Index & middle up together", "V": "Index & middle up, spread (peace)",
        "W": "Index, middle & ring up", "X": "Index finger hooked",
        "Y": "Pinky & thumb out (hang loose)", "Z": "Index draws Z in air"
    }

    cols = st.columns(6)
    for i, (letter, desc) in enumerate(asl_descriptions.items()):
        with cols[i % 6]:
            st.markdown(f"""
            <div style="background:#1e1b4b;border-radius:10px;padding:12px;
                        text-align:center;margin:4px;border:1px solid #4c1d95;">
                <div style="font-size:36px;color:#a78bfa;font-weight:bold;">{letter}</div>
                <div style="font-size:10px;color:#9ca3af;margin-top:4px;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
