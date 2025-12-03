import os
import sys
import argparse
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from audiomentations import Compose, AddGaussianNoise, Gain
from config import (
    SAMPLE_RATE, DURATION, SAMPLES, N_MELS, HOP_LENGTH, N_FFT,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE, BATCH_SIZE, EPOCHS,
    LEARNING_RATE, DROPOUT_RATE, EARLY_STOPPING_PATIENCE,
    DRONE_AUDIO_DIR, NO_DRONE_AUDIO_DIR, MODEL_PATH
)

# Data augmentation pipeline
augmenter = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
    Gain(min_gain_db=-6, max_gain_db=6, p=0.5)
])





###############################################################################
# 1. PREPROCESSING
###############################################################################

def load_audio_augmented(path, sample_rate=SAMPLE_RATE, duration=DURATION):
    """Load and augment audio file."""
    try:
        samples = int(sample_rate * duration)
        audio, sr = librosa.load(path, sr=sample_rate)

        if len(audio) < samples:
            padding = samples - len(audio)
            audio = np.pad(audio, (0, padding))
        else:
            audio = audio[:samples]
       
        audio = augmenter(samples=audio, sample_rate=sample_rate) 

        return audio
    except Exception as e:
        print(f"Error loading audio {path}: {e}")
        return None

def load_audio(path, sample_rate=SAMPLE_RATE, duration=DURATION):
    """Load audio file without augmentation."""
    try:
        samples = int(sample_rate * duration)
        audio, sr = librosa.load(path, sr=sample_rate)

        if len(audio) < samples:
            padding = samples - len(audio)
            audio = np.pad(audio, (0, padding))
        else:
            audio = audio[:samples]

        return audio
    except Exception as e:
        print(f"Error loading audio {path}: {e}")
        return None


def audio_to_mel(audio):
    """Convert audio waveform to Mel-spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def normalize(mel):
    """Normalize Mel-spectrogram using Z-score normalization."""
    mean = np.mean(mel)
    std = np.std(mel) + 1e-6
    return (mel - mean) / std


def preprocess_audio(path):
    """Full preprocessing pipeline: load, augment, convert to Mel, normalize."""
    audio = load_audio_augmented(path)
    if audio is None:
        return None
    mel = audio_to_mel(audio)
    mel_norm = normalize(mel)
    mel_norm = mel_norm[..., np.newaxis]
    return mel_norm


###############################################################################
# 2. LOAD DATA AND BUILD DATASET
###############################################################################

def load_dataset(base_dir):
    """Load and preprocess audio dataset from directory structure."""
    X = []
    y = []

    classes = {"drone": 1, "no_drone": 0}

    for class_name, label in classes.items():
        class_dir = os.path.join(base_dir, class_name)
        
        if not os.path.exists(class_dir):
            print(f"Warning: Directory {class_dir} does not exist. Skipping.")
            continue

        for file in os.listdir(class_dir):
            if file.endswith(".wav") or file.endswith(".mp3"):
                path = os.path.join(class_dir, file)

                mel = preprocess_audio(path)
                if mel is not None:
                    X.append(mel)
                    y.append(label)
                    print(f"Processed: {path}")

    if len(X) == 0:
        raise ValueError("No valid audio files found in dataset!")
    
    return np.array(X), np.array(y)


###############################################################################
# 3. MODEL DEFINITION
###############################################################################

def build_model(input_shape):
    """Build CNN model for audio classification."""
    model = tf.keras.Sequential([
        tf.keras.layers.SeparableConv2D(16, (3, 3), activation="relu", padding="same", input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.SeparableConv2D(32, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.SeparableConv2D(64, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(DROPOUT_RATE),

        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model


###############################################################################
# 4. TRAINING
###############################################################################

def train_model(model, X_train, y_train, X_val, y_val):
    """Train the model with early stopping."""
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=EARLY_STOPPING_PATIENCE, 
            restore_best_weights=True
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    return history


###############################################################################
# 5. EVALUATION
###############################################################################

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance on test set."""
    preds = (model.predict(X_test) > 0.5).astype("int32")

    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))


###############################################################################
# 6. MAIN
###############################################################################

def main(args):
    """Main training pipeline."""
    base_dir = args.data_dir
    output_path = args.output

    print("Loading dataset…")
    try:
        X, y = load_dataset(base_dir)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    print(f"Loaded {len(X)} samples")
    print("Splitting dataset…")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=RANDOM_STATE
    )

    print("Building model…")
    model = build_model(input_shape=X_train[0].shape)

    print("Training…")
    train_model(model, X_train, y_train, X_val, y_val)

    print("Evaluating…")
    evaluate_model(model, X_test, y_test)

    print(f"Saving model to {output_path}…")
    model.save(output_path)
    print(f"Model saved as {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train drone audio detection model")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Path to data directory containing drone/ and no_drone/ folders"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=MODEL_PATH,
        help="Path to save trained model"
    )
    args = parser.parse_args()
    
    main(args)
