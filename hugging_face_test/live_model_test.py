import sys
import os
import argparse
import sounddevice as sd
import numpy as np
import torch
import time
from transformers import AutoProcessor, AutoModelForAudioClassification
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
SAMPLE_RATE = 16000
DURATION = 1.0       # Total duration per recording in seconds
WINDOW_SIZE = 0.5    # Sliding window in seconds
CHECK_INTERVAL = 0.1 # Pause between windows
AUDIO_GAIN = 20.0    # Audio amplification factor
PREDICTION_THRESHOLD = 0.5

def load_hf_model(model_name):
    """Load Hugging Face model and processor with error handling."""
    try:
        print(f"Loading model: {model_name}")
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModelForAudioClassification.from_pretrained(model_name)
        model.eval()  # Evaluation mode
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        print(f"Model loaded on device: {device}")
        return processor, model, device
    except Exception as e:
        raise RuntimeError(f"Error loading Hugging Face model '{model_name}': {e}") 


def record_audio(duration=DURATION):
    """Record audio from microphone."""
    audio = sd.rec(int(SAMPLE_RATE * duration), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    return audio.flatten()

def sliding_window_prediction(audio, processor, model, device, threshold=PREDICTION_THRESHOLD):
    """Apply sliding window prediction using Hugging Face model."""
    step = int(WINDOW_SIZE * SAMPLE_RATE)
    preds = []
    for start in range(0, len(audio) - step + 1, step):
        window = audio[start:start+step]
        # Apply gain
        window = np.clip(window * AUDIO_GAIN, -1.0, 1.0)
        inputs = processor(window, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            prob = torch.sigmoid(logits).cpu().numpy()[0][0]
            preds.append(prob)
    return np.mean(preds)

def predict_from_mic(processor, model, device, threshold=PREDICTION_THRESHOLD):
    """Continuous drone detection from microphone using Hugging Face model."""
    try:
        print("Starting continuous drone detection. Press Ctrl+C to stop.")
        while True:
            audio = record_audio()
            max_amp = np.max(audio)
            min_amp = np.min(audio)
            print(f"Audio amplitude -> Max: {max_amp:.5f}, Min: {min_amp:.5f}")
            
            pred = sliding_window_prediction(audio, processor, model, device, threshold)
            # Note: Inverted logic based on model output
            result = 'NO DRONE' if pred > threshold else 'DRONE'
            print(f"Aggregated Prediction: {pred:.6f} => {result}")
            
            time.sleep(CHECK_INTERVAL)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print(f"\nError during detection: {e}", file=sys.stderr)
        sys.exit(1)


def main(args):
    """Main live detection pipeline for Hugging Face model."""
    try:
        processor, model, device = load_hf_model(args.model)
        predict_from_mic(processor, model, device, args.threshold)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live drone detection using Hugging Face model")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("HF_MODEL_NAME", "your-username/drone-audio-detection"),
        help="Hugging Face model name (can also use HF_MODEL_NAME env var)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=PREDICTION_THRESHOLD,
        help="Prediction threshold (default: 0.5)"
    )
    args = parser.parse_args()
    
    main(args)
