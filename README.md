# Music Genre Classification MVP

A simple   music genre classification using CNN and RNN on audio spectrograms with a beautiful web interface.

## Overview

This project implements a hybrid deep learning approach that combines:
- **CNN**: For spatial feature extraction from spectrograms
- **RNN/LSTM**: For temporal sequence modeling
- **Web UI**: User-friendly interface for audio upload and prediction

## Features

- 🎵 **Interactive Web UI** - Upload audio files and get instant genre predictions
- 🧠 **CNN-RNN Hybrid Architecture** - Combines spatial and temporal feature learning
- 📊 **Real-time Visualization** - View spectrograms and prediction charts
- 🎯 **Multiple Audio Formats** - Support for WAV, MP3, FLAC, M4A
- 📈 **Training Pipeline** - Complete training script with visualization
- 🎨 **Beautiful Interface** - Modern, responsive design with Streamlit

## Quick Start

### 1. Install Dependencies
```bash
# Option 1: Use the installer script
python install_dependencies.py

# Option 2: Install manually
pip install -r requirements.txt
```

### 2. Launch the Web Interface
```bash
# Option 1: Use the batch file (Windows)
start_ui.bat

# Option 2: Use the Python launcher
python run_ui.py

# Option 3: Launch directly
streamlit run app.py
```

The web interface will open in your browser at `http://localhost:8501`

**Note**: If you haven't installed the dependencies yet, the app will run in demo mode with dummy predictions. Install the dependencies to use the full functionality.

### 3. Use the Interface
1. **Load Model**: Click "Load Model" in the sidebar
2. **Upload Audio**: Drag and drop or select an audio file
3. **Predict**: Click "Predict Genre" to get results
4. **View Results**: See genre predictions, confidence scores, and spectrograms

## Training Your Own Model

### 1. Prepare Data
Create the following directory structure:
```
data/
└── audio/
    ├── blues/
    │   ├── track1.wav
    │   └── track2.wav
    ├── classical/
    │   ├── track1.wav
    │   └── track2.wav
    └── rock/
        ├── track1.wav
        └── track2.wav
```

### 2. Train the Model
```bash
python train.py
```

### 3. View Results
- Training plots saved as `training_history.png`
- Confusion matrix saved as `confusion_matrix.png`
- Model saved as `models/trained_model.pth`

## Web Interface Features

### 🎛️ Sidebar Controls
- **Model Selection**: Choose between Simple CNN and CNN-RNN Hybrid
- **Audio Settings**: Adjust sample rate and duration
- **Model Loading**: Load pre-trained models

### 📁 Main Interface
- **File Upload**: Drag-and-drop audio file upload
- **Real-time Processing**: Instant audio analysis
- **Prediction Results**: Genre probabilities with confidence scores
- **Visualizations**: Interactive spectrograms and prediction charts

### 📊 Results Display
- **Top Prediction**: Most likely genre with confidence
- **Probability Chart**: Bar chart showing all genre probabilities
- **Spectrogram**: Visual representation of the audio
- **File Information**: Audio file details and processing info

## Model Architecture

### CNN-RNN Hybrid Model
1. **Audio Preprocessing**: Convert audio to mel-spectrograms (128 mel bins)
2. **CNN Feature Extraction**: Extract spatial features from each time frame
3. **RNN Temporal Modeling**: Process feature sequences with bidirectional LSTM
4. **Classification**: Output genre probabilities using fully connected layers

### Simple CNN Model
- Faster training and inference
- Good for quick prototyping
- Suitable for smaller datasets

## Supported Genres

The model can classify the following 10 genres:
- Blues, Classical, Country, Disco, Hip-Hop
- Jazz, Metal, Pop, Reggae, Rock

## File Structure

```
music/
├── app.py                 # Streamlit web interface
├── train.py              # Training script
├── requirements.txt      # Dependencies
├── README.md            # This file
├── data/                # Data directory
│   └── audio/           # Audio files organized by genre
├── models/              # Model files
│   └── cnn_rnn_model.py # Model definitions
└── utils/               # Utility functions
    └── audio_processor.py # Audio processing utilities
```

## Technical Details

- **Framework**: PyTorch
- **UI Framework**: Streamlit
- **Audio Processing**: torchaudio, librosa
- **Visualization**: Plotly, Matplotlib
- **Input Format**: Mel-spectrograms (128 × 431)
- **Output**: 10-class genre probabilities

## Demo

For a quick demo without training:
1. Run `streamlit run app.py`
2. Load the demo model
3. Upload any audio file (30 seconds recommended)
4. Get instant genre predictions!

## Contributing

Feel free to contribute by:
- Adding new model architectures
- Improving the UI/UX
- Adding more audio formats
- Enhancing visualization features
