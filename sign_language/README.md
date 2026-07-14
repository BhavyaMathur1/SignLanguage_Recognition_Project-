# 🤟 Real-Time Sign Language Recognition
**Project 7 — ElevateLabs SIP**

## 📁 Project Structure
```
sign_language/
├── sign_language.py                      # Main pipeline (train / collect / predict)
├── app/
│   └── dashboard.py                      # Streamlit web dashboard
├── notebooks/
│   └── sign_language_notebook.ipynb      # Step-by-step Jupyter notebook
├── dataset/                              # Auto-generated dataset files
├── models/                               # Saved model (auto-generated after training)
├── outputs/                              # Plots & graphs (auto-generated)
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Open in VS Code
Open this folder in VS Code. Install the Python & Jupyter extensions.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Collect Dataset (Real Gestures via Webcam)
```bash
python sign_language.py
# Choose option 2
# Press SPACE to capture each gesture, follow on-screen prompts
```

### 4. Train the Model
```bash
python sign_language.py
# Choose option 1
# Model auto-saves to models/sign_language_model.keras
```

### 5. Real-Time Webcam Prediction
```bash
python sign_language.py
# Choose option 3
# Show hand gestures to webcam — letters appear on screen
```

### 6. Launch Streamlit Dashboard
```bash
streamlit run app/dashboard.py
```

### 7. Or use the Jupyter Notebook
```bash
jupyter notebook notebooks/sign_language_notebook.ipynb
```

## 🧠 How It Works

```
Webcam Frame
    ↓
MediaPipe Hand Detection
    ↓
21 Landmarks × (x, y, z) = 63 Features
    ↓
Dense Neural Network (256 → 128 → 64 → Softmax)
    ↓
Predicted Letter (A–Z) + Confidence Score
    ↓
Letters combined into Words on screen
```

## 🎯 Model Architecture
| Layer | Units | Activation |
|-------|-------|------------|
| Dense | 256 | ReLU |
| BatchNorm + Dropout(0.3) | — | — |
| Dense | 128 | ReLU |
| BatchNorm + Dropout(0.3) | — | — |
| Dense | 64 | ReLU |
| Dense (Output) | 26 | Softmax |

## 📦 Deliverables
- [x] Main ML Pipeline Script
- [x] Jupyter Notebook (step-by-step)
- [x] Real-Time Webcam Prediction
- [x] Streamlit Dashboard (Live + Image + ASL Reference)
- [x] Trained Model (`models/sign_language_model.keras`)
- [x] Evaluation Plots (`outputs/`)

---
*ElevateLabs Internship Program | Summer 2026*
