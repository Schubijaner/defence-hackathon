# Drone Audio Detection - Hackathon Project

Dieses Repository enthält einen Ausschnitt aus einem Projekt, das im Rahmen eines Defence Hackathons entwickelt wurde. Ziel war es, Drohnen anhand ihrer Audiocharakteristik automatisch zu erkennen und zu klassifizieren.

## 🎯 Projektziel

Entwicklung eines Machine Learning-basierten Systems zur Echtzeit-Erkennung von Drohnen durch Audioanalyse. Das System soll in der Lage sein, Drohnengeräusche von anderen Umgebungsgeräuschen zu unterscheiden.

## 🧠 Ansätze

### 1. Custom CNN Model

Ein eigenes Convolutional Neural Network wurde trainiert, um Mel-Spektrogramme von Audioaufnahmen zu klassifizieren. Die Implementierung befindet sich in `drone_audio_train.py`.

#### Tech Stack & Frameworks

- **TensorFlow/Keras**: Deep Learning Framework für Modellarchitektur und Training
- **Librosa**: Audio-Processing und Feature-Extraktion (Mel-Spektrogramme)
- **NumPy**: Numerische Operationen und Array-Manipulation
- **scikit-learn**: Train/Test-Split und Evaluation-Metriken
- **Audiomentations**: Data Augmentation (Gaussian Noise, Gain-Variationen)

#### Modellarchitektur

- **Input**: Mel-Spektrogramme (64 Mel-Bänder, 2 Sekunden Audio)
- **Architektur**: 
  - 3x SeparableConv2D-Layer (16, 32, 64 Filter) mit Batch Normalization
  - MaxPooling zur Dimensionsreduktion
  - GlobalAveragePooling2D zur Feature-Aggregation
  - Dropout (0.3)
  - Binary Classification Output (Sigmoid)
- **Training**: 
  - Loss: Binary Crossentropy
  - Early Stopping bei Val-Loss-Plateau

#### Preprocessing-Pipeline

1. **Audio-Laden**: 16 kHz Sampling Rate, 2 Sekunden Dauer
2. **Data Augmentation**: Gaussian Noise + Gain-Variationen
3. **Mel-Spektrogramm**: 64 Mel-Bänder, 1024 FFT, 256 Hop Length
4. **Normalisierung**: Z-Score-Normalisierung pro Sample

### 2. Hugging Face Ansatz

Parallel wurde ein Ansatz mit vortrainierten Modellen aus dem Hugging Face Model Hub evaluiert. Dieser Ansatz nutzte bereits auf Audio-Klassifikation trainierte Modelle.

**Hinweis**: Die Hugging Face-Logik wurde letztendlich auf dem Server implementiert und ist nicht vollständig in diesem Repository enthalten.

## 📁 Projektstruktur

```
defence-hackathon/
├── config.py                  # Central configuration file
├── requirements.txt           # Python dependencies
├── .env.example              # Environment variables template
├── drone_audio_train.py       # Training script for custom CNN
├── test_model.py              # Model testing script
├── live_model_test.py         # Real-time inference from microphone
├── hugging_face_test/         # Hugging Face experiments
│   └── live_model_test.py    # Live detection with HF model
├── data/                      # Training data (not included)
│   ├── drone/                 # Drone audio samples
│   └── no_drone/              # Negative samples
├── drone_cnn_model.h5         # Trained Keras model (not included)
└── .gitignore                 # Git ignore rules
```

## 🚀 Setup & Installation

### Voraussetzungen

- Python 3.8+
- pip

### Datensatz vorbereiten

Für das Training wird ein Datensatz mit Drohnen- und Nicht-Drohnen-Audio benötigt:

```
data/
├── drone/          # WAV/MP3-Dateien mit Drohnengeräuschen
└── no_drone/       # WAV/MP3-Dateien ohne Drohnengeräusche
```

**Empfohlene Audio-Eigenschaften:**
- Format: WAV oder MP3
- Mindestlänge: 2 Sekunden
- Sample Rate: beliebig (wird automatisch auf 16 kHz konvertiert)



### Installation

```bash
# Virtual Environment erstellen
python -m venv venv

# Aktivieren (Windows)
.\venv\Scripts\activate

# Dependencies installieren
pip install -r requirements.txt
```

### Umgebungsvariablen (Optional)

Für Hugging Face Modelle, kopiere `.env.example` zu `.env`:

```bash
cp .env.example .env
# Dann .env editieren und HF_MODEL_NAME setzen
```

## 📊 Training

```bash
# Modell mit Standard-Einstellungen trainieren
python drone_audio_train.py

# Mit benutzerdefinierten Pfaden
python drone_audio_train.py --data-dir ./my_data --output ./my_model.h5
```

**CLI-Optionen:**
- `--data-dir`: Pfad zum Datenverzeichnis (Standard: `data/`)
- `--output`: Pfad für das gespeicherte Modell (Standard: `drone_cnn_model.h5`)

Das Skript:
1. Lädt Audio-Daten aus `data/drone/` und `data/no_drone/`
2. Preprocesst die Daten (Mel-Spektrogramme + Augmentation)
3. Trainiert das CNN-Modell
4. Evaluiert auf Testdaten
5. Speichert das Modell

## 🧪 Inferenz

### Einzelne Audio-Datei testen

```bash
# Standard-Modell und Audio-Datei
python test_model.py --audio output.wav

# Benutzerdefiniertes Modell und Threshold
python test_model.py --audio my_audio.wav --model ./custom_model.h5 --threshold 0.7
```

**CLI-Optionen:**
- `--audio`: Pfad zur Audio-Datei (Standard: `output.wav`)
- `--model`: Pfad zum Modell (Standard: `drone_cnn_model.h5`)
- `--threshold`: Erkennungsschwelle (Standard: `0.5`)

### Live-Erkennung vom Mikrofon

```bash
# Mit Standard-Einstellungen
python live_model_test.py

# Mit benutzerdefiniertem Threshold
python live_model_test.py --threshold 0.6
```

**CLI-Optionen:**
- `--model`: Pfad zum Modell (Standard: `drone_cnn_model.h5`)
- `--threshold`: Erkennungsschwelle (Standard: `0.5`)

### Hugging Face Model (Optional)

```bash
# Mit Umgebungsvariable
export HF_MODEL_NAME="your-username/your-model"
python hugging_face_test/live_model_test.py

# Oder direkt als Argument
python hugging_face_test/live_model_test.py --model your-username/your-model
```

## 📈 Ergebnisse

Die Modellperformance wurde anhand von Precision, Recall und F1-Score gemessen. Details werden während des Trainings ausgegeben.

## ⚠️ Hinweise

- **Daten nicht enthalten**: Trainingsdaten (`data/`) und große Modell-Dateien sind aus dem Repository ausgeschlossen (siehe `.gitignore`).
- **Hackathon-Kontext**: Dieser Code stellt einen Proof-of-Concept dar und ist nicht für Production-Einsatz optimiert.
- **Konfiguration**: Alle Parameter können in `config.py` zentral angepasst werden.
- **Environment Variables**: Sensitive Werte (z.B. HF Model Names) sollten über `.env` gesetzt werden.

## 🔧 Technische Details

### Audio-Parameter

- Sample Rate: 16 kHz
- Audio-Dauer: 2 Sekunden (32.000 Samples)
- FFT-Größe: 1024
- Hop Length: 256
- Mel-Bänder: 64

### Model Performance

- Input Shape: (64, 126, 1) - Mel-Spektrogramm
- Parameter: ~40k trainierbare Parameter
- Training: Early Stopping mit 5 Epochs Patience

## 📝 Lizenz

Dieses Projekt wurde im Rahmen eines Hackathons entwickelt und dient ausschließlich zu Demonstrationszwecken.

---

**Entwickelt während des Defence Hackathons** | Audio-basierte Drohnenerkennung
