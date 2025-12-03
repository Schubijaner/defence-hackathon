"""
Configuration file for drone audio detection project.
Centralizes all paths, parameters, and model settings.
"""

import os

# ============================================================================
# PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "drone_cnn_model.h5")

# Training data directories
DRONE_AUDIO_DIR = os.path.join(DATA_DIR, "drone")
NO_DRONE_AUDIO_DIR = os.path.join(DATA_DIR, "no_drone")

# ============================================================================
# AUDIO PARAMETERS
# ============================================================================
SAMPLE_RATE = 16000
DURATION = 2.0  # seconds
SAMPLES = int(SAMPLE_RATE * DURATION)

# Mel-spectrogram parameters
N_MELS = 64
HOP_LENGTH = 256
N_FFT = 1024

# ============================================================================
# TRAINING PARAMETERS
# ============================================================================
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3
EARLY_STOPPING_PATIENCE = 5

# ============================================================================
# INFERENCE PARAMETERS
# ============================================================================
PREDICTION_THRESHOLD = 0.5

# Live detection parameters
LIVE_DURATION = 1.0  # seconds per recording
WINDOW_SIZE = 0.2  # seconds for sliding window
CHECK_INTERVAL = 0.05  # seconds between windows
AUDIO_GAIN = 20.0  # amplification factor

# ============================================================================
# HUGGING FACE MODEL (Optional)
# ============================================================================
# Replace with your own model or use environment variable
HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "your-username/drone-audio-detection")

# ============================================================================
# VISUALIZATION
# ============================================================================
PLOT_WAVEFORM = False  # Set to True to display waveforms during live detection
