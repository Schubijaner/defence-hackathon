import sys
import argparse
import os
import tensorflow as tf
import numpy as np
from drone_audio_train import preprocess_audio
from tensorflow.keras.models import load_model
from config import MODEL_PATH, PREDICTION_THRESHOLD

# ----------------------------------------------------------
# 1. Load model
# ----------------------------------------------------------
def load_trained_model(model_path):
    """Load trained Keras model with error handling."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    try:
        model = load_model(model_path)
        print(f"Model loaded from {model_path}")
        return model
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")

# ----------------------------------------------------------
# 2. Prepare test file
# ----------------------------------------------------------
def predict_audio_file(model, audio_path, threshold=PREDICTION_THRESHOLD):
    """Predict drone detection for a single audio file."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    print(f"Processing: {audio_path}")
    mel = preprocess_audio(audio_path)
    
    if mel is None:
        raise ValueError(f"Failed to preprocess audio: {audio_path}")
    
    mel = np.expand_dims(mel, axis=0)  # (1, 64, time, 1)

    # ----------------------------------------------------------
    # 3. Prediction
    # ----------------------------------------------------------
    pred = model.predict(mel, verbose=0)[0][0]

    print(f"Prediction score: {pred:.4f}")
    if pred > threshold:
        print("✓ DRONE DETECTED")
        return True
    else:
        print("✗ No drone sound detected")
        return False


def main(args):
    """Main prediction pipeline."""
    try:
        model = load_trained_model(args.model)
        predict_audio_file(model, args.audio, args.threshold)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test drone audio detection model")
    parser.add_argument(
        "--audio",
        type=str,
        default="output.wav",
        help="Path to audio file to test"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_PATH,
        help="Path to trained model file"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=PREDICTION_THRESHOLD,
        help="Prediction threshold (default: 0.5)"
    )
    args = parser.parse_args()
    
    main(args)
