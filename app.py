import streamlit as st
import librosa
import numpy as np
import joblib
import os

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)

# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATH = "model/emotion_svm.pkl"
SCALER_PATH = "model/scaler.pkl"
ENCODER_PATH = "model/label_encoder.pkl"

# ============================================================
# LOAD TRAINED MODELS
# ============================================================

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# ============================================================
# FEATURE EXTRACTION
# EXACTLY 192 FEATURES USED DURING SVM TRAINING
# ============================================================

def extract_features(file_path):

    try:

        # Load audio
        audio, sr = librosa.load(
            file_path,
            sr=22050
        )

        features = []

        # ----------------------------------------------------
        # MFCC
        # 40 mean + 40 std = 80
        # ----------------------------------------------------

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=40
        )

        features.extend(np.mean(mfcc, axis=1))
        features.extend(np.std(mfcc, axis=1))

        # ----------------------------------------------------
        # DELTA MFCC
        # 40 mean + 40 std = 80
        # ----------------------------------------------------

        delta = librosa.feature.delta(mfcc)

        features.extend(np.mean(delta, axis=1))
        features.extend(np.std(delta, axis=1))

        # ----------------------------------------------------
        # CHROMA
        # 12 mean + 12 std = 24
        # ----------------------------------------------------

        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=sr
        )

        features.extend(np.mean(chroma, axis=1))
        features.extend(np.std(chroma, axis=1))

        # ----------------------------------------------------
        # SPECTRAL FEATURES
        # 4 features × 2 = 8
        # ----------------------------------------------------

        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=sr
        )

        spectral_bandwidth = librosa.feature.spectral_bandwidth(
            y=audio,
            sr=sr
        )

        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=sr
        )

        zero_crossing = librosa.feature.zero_crossing_rate(
            audio
        )

        for feature in [
            spectral_centroid,
            spectral_bandwidth,
            spectral_rolloff,
            zero_crossing
        ]:

            features.append(np.mean(feature))
            features.append(np.std(feature))

        # Convert to numpy array
        features = np.array(features, dtype=np.float32)

        return features

    except Exception as e:

        st.error(f"Error extracting features: {e}")

        return None


# ============================================================
# USER INTERFACE
# ============================================================

st.title("🎙️ Speech Emotion Recognition")

st.write(
    "Upload a speech audio file and the trained SVM model "
    "will predict the emotion expressed in the speech."
)

st.divider()

# ============================================================
# FILE UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "Upload an audio file",
    type=["wav", "mp3", "ogg", "flac"]
)

# ============================================================
# PREDICTION
# ============================================================

if uploaded_file is not None:

    # Play uploaded audio
    st.audio(uploaded_file)

    # Temporary file
    temp_file = "temp_audio.wav"

    try:

        # Save uploaded audio
        with open(temp_file, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # ----------------------------------------------------
        # FEATURE EXTRACTION
        # ----------------------------------------------------

        st.write("### 🔍 Extracting audio features...")

        features = extract_features(temp_file)

        if features is None:
            st.error("Feature extraction failed.")
            st.stop()

        # Show feature shape
        st.write(
            f"Extracted feature shape: `{features.shape}`"
        )

        st.write(
            f"Number of features: `{len(features)}`"
        )

        # ----------------------------------------------------
        # CHECK FEATURE COUNT
        # ----------------------------------------------------

        if len(features) != 192:

            st.error(
                f"Expected 192 features, "
                f"but got {len(features)} features."
            )

            st.stop()

        st.success(
            "Feature extraction successful! "
            "192 features detected."
        )

        # ----------------------------------------------------
        # RESHAPE
        # ----------------------------------------------------

        features = features.reshape(1, -1)

        # ----------------------------------------------------
        # SCALE FEATURES
        # ----------------------------------------------------

        features_scaled = scaler.transform(features)

        st.write("### 🤖 Running SVM prediction...")

        # ----------------------------------------------------
        # SVM PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(features_scaled)

        predicted_class = prediction[0]

        st.write(
            f"SVM predicted class: `{predicted_class}`"
        )

        # ----------------------------------------------------
        # HANDLE LABEL FORMAT
        # ----------------------------------------------------
        #
        # IMPORTANT:
        # The SVM was trained using emotion names directly.
        # Therefore prediction can already be:
        #
        # "angry", "calm", "happy", etc.
        #
        # We only use LabelEncoder if the SVM returns
        # a numerical class.
        # ----------------------------------------------------

        if isinstance(predicted_class, str):

            emotion = predicted_class

        else:

            try:

                emotion = label_encoder.inverse_transform(
                    [int(predicted_class)]
                )[0]

            except Exception:

                st.error(
                    f"Could not convert predicted class "
                    f"{predicted_class} to an emotion label."
                )

                st.stop()

        # ----------------------------------------------------
        # DISPLAY RESULT
        # ----------------------------------------------------

        st.success(
            f"🎯 Predicted Emotion: **{emotion.upper()}**"
        )

    except Exception as e:

        st.error(
            f"Something went wrong: {e}"
        )

    finally:

        # ----------------------------------------------------
        # DELETE TEMPORARY FILE
        # ----------------------------------------------------

        if os.path.exists(temp_file):

            try:
                os.remove(temp_file)
            except:
                pass