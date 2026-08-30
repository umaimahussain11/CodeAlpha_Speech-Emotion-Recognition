# 🎙️ Speech Emotion Recognition

A machine learning project that recognizes human emotions from speech audio using **audio signal processing and a Support Vector Machine (SVM)** classifier.

The project extracts meaningful acoustic features from speech recordings and uses a trained SVM model to classify the speaker's emotion into one of eight emotion categories.

## 🚀 Demo

The project includes a **Streamlit web application** where users can upload an audio file and receive a predicted emotion.

### Supported Audio Formats

- WAV
- MP3
- OGG
- FLAC

## 🎯 Emotions Recognized

The model can classify speech into the following emotions:

- Angry
- Calm
- Disgust
- Fearful
- Happy
- Neutral
- Sad
- Surprised

## 🧠 Machine Learning Approach

The project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

### Feature Extraction

A total of **192 audio features** are extracted from each speech recording.

The feature vector contains:

| Feature Group | Features |
|---|---:|
| MFCC Mean | 40 |
| MFCC Standard Deviation | 40 |
| Delta MFCC Mean | 40 |
| Delta MFCC Standard Deviation | 40 |
| Chroma Mean | 12 |
| Chroma Standard Deviation | 12 |
| Spectral & Zero-Crossing Features | 8 |
| **Total** | **192** |

The extracted features capture information about the spectral characteristics and temporal properties of the speech signal.

### Model

A **Support Vector Machine (SVM)** classifier is used for emotion classification.

Before prediction, the extracted feature vector is standardized using the same `StandardScaler` used during model training.

The trained components are:

- `emotion_svm.pkl` — trained SVM classifier
- `scaler.pkl` — feature scaler
- `label_encoder.pkl` — emotion label encoder

## 📊 Model Evaluation

Hyperparameter experimentation was performed using different values of `C` and `gamma`.

The best validation result obtained during experimentation was:

**Validation Accuracy: 53.89%**

with:

```text
C = 10
gamma = 0.001
```

The final model achieved:

**Test Accuracy: 37.22%**

Because speech emotion recognition is a challenging multi-class classification problem, performance can vary depending on speaker characteristics, recording conditions, and acoustic similarity between emotions.

## 🛠️ Tech Stack

- Python
- NumPy
- Pandas
- Librosa
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib
- Jupyter Notebook

## 📂 Project Structure

```text
Speech-Emotion-Recognition/
│
├── model/
│   ├── emotion_svm.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── notebook/
│   └── emotion_recognition.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

> The dataset is not included in this repository because of its size and licensing/distribution considerations.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/umaimahussain11/Speech-Emotion-Recognition.git
cd Speech-Emotion-Recognition
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit application using:

```bash
python -m streamlit run app.py
```

The application will open in your browser.

Upload a supported audio file and the application will:

1. Load the uploaded audio.
2. Extract the 192 audio features.
3. Standardize the features.
4. Pass them to the trained SVM model.
5. Convert the predicted class into the corresponding emotion.
6. Display the predicted emotion.

## 🔬 Notebook

The complete machine learning workflow is available in:

```text
notebook/emotion_recognition.ipynb
```

It contains the data processing, feature extraction, model training, hyperparameter experimentation, evaluation, and model saving steps.

## 📌 Future Improvements

Possible improvements include:

- Experimenting with additional audio features.
- Using MFCC sequences instead of only statistical summaries.
- Comparing SVM with Random Forest, XGBoost, CNN, and other deep learning approaches.
- Applying data augmentation to speech recordings.
- Improving class-level performance, particularly for difficult emotion categories.
- Evaluating the model using additional speech emotion datasets.
- Deploying the Streamlit application online.

## 👩‍💻 Author

**Umaima Hussain**

B.Tech Student | AI/ML Enthusiast

---

⭐ If you find this project useful, feel free to explore the notebook and experiment with the model.