import sys
import argparse
import os
import sounddevice as sd
import numpy as np
import tensorflow as tf
import librosa
import time
import matplotlib.pyplot as plt
from config import (
    MODEL_PATH, SAMPLE_RATE, LIVE_DURATION, WINDOW_SIZE, 
    CHECK_INTERVAL, AUDIO_GAIN, PLOT_WAVEFORM, PREDICTION_THRESHOLD,
    N_MELS, HOP_LENGTH, N_FFT
)

def load_model_safe(model_path):
    """Load Keras model with error handling."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"Model loaded from {model_path}")
        return model
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")


def record_audio(duration=LIVE_DURATION):
    """Record audio from microphone."""
    audio = sd.rec(int(SAMPLE_RATE * duration), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    audio = audio.flatten()
    return audio

def check_microphone(audio):
    """Check microphone input levels and optionally plot waveform."""
    max_amp = np.max(audio)
    min_amp = np.min(audio)
    print(f"Audio amplitude -> Max: {max_amp:.5f}, Min: {min_amp:.5f}")
    if PLOT_WAVEFORM:
        plt.figure(figsize=(10,3))
        plt.plot(audio)
        plt.title("Audio Waveform")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.show()

def preprocess_audio(audio):
    """Preprocess audio for model inference."""
    # Apply gain and clip
    audio = audio * AUDIO_GAIN
    audio = np.clip(audio, -1.0, 1.0)

    # Convert to Mel-spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-6)
    mel = mel[..., np.newaxis]
    return mel

def sliding_window_prediction(audio, model, threshold=PREDICTION_THRESHOLD):
    """Apply sliding window prediction across audio."""
    step = int(WINDOW_SIZE * SAMPLE_RATE)
    preds = []
    for start in range(0, len(audio) - step + 1, step):
        window = audio[start:start+step]
        mel = preprocess_audio(window)
        pred = model.predict(np.expand_dims(mel, 0), verbose=0)[0][0]
        preds.append(pred)
    return np.mean(preds)

def predict_from_mic(model, threshold=PREDICTION_THRESHOLD):
    """Continuous drone detection from microphone input."""
    try:
        print("Starting continuous drone detection. Press Ctrl+C to stop.")
        while True:
            audio = record_audio()
            
            # Check microphone levels
            check_microphone(audio)
            
            pred = sliding_window_prediction(audio, model, threshold)
            result = 'DRONE' if pred > threshold else 'NO DRONE'
            print(f"Aggregated Prediction: {pred:.6f} => {result}")
            
            time.sleep(CHECK_INTERVAL)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print(f"\nError during detection: {e}", file=sys.stderr)
        sys.exit(1)


def main(args):
    """Main live detection pipeline."""
    try:
        model = load_model_safe(args.model)
        predict_from_mic(model, args.threshold)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live drone audio detection from microphone")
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
