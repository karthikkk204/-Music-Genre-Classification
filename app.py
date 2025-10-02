"""
Streamlit UI for Music Genre Classification
A user-friendly interface for uploading audio files and predicting music genres.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import os
from typing import Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

# Try to import optional dependencies
try:
    import torch
    import torchaudio
    import librosa
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    st.warning("⚠️ PyTorch dependencies not installed. Please run: pip install -r requirements.txt")

# Import our custom modules (only if torch is available)
if TORCH_AVAILABLE:
    try:
        from utils.audio_processor import AudioProcessor
        from models.cnn_rnn_model import create_model, SimpleCNNModel
    except ImportError as e:
        st.error(f"Error importing custom modules: {e}")
        TORCH_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .upload-section {
        border: 2px dashed #1f77b4;
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None

# Genre labels (common genres)
GENRE_LABELS = [
    "Blues", "Classical", "Country", "Disco", "Hip-Hop", 
    "Jazz", "Metal", "Pop", "Reggae", "Rock"
]

@st.cache_resource
def load_model():
    """Load the pre-trained model (placeholder for now)."""
    if not TORCH_AVAILABLE:
        return None
    
    try:
        # For demo purposes, create a simple model
        # In production, you would load a trained model here
        model = SimpleCNNModel(
            num_classes=len(GENRE_LABELS),
            input_height=128,  # Mel bins
            input_width=431    # Time frames for 30s audio
        )
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def load_processor():
    """Load the audio processor."""
    if not TORCH_AVAILABLE:
        return None
    
    return AudioProcessor(
        sample_rate=22050,
        n_mels=128,
        n_fft=2048,
        hop_length=512,
        duration=30.0
    )

def create_spectrogram_plot(mel_spec, title: str = "Mel-Spectrogram") -> go.Figure:
    """Create an interactive spectrogram plot."""
    # Handle both torch tensors and numpy arrays
    if hasattr(mel_spec, 'numpy'):
        data = mel_spec.numpy()
    else:
        data = mel_spec
    
    fig = go.Figure(data=go.Heatmap(
        z=data,
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title="Log Magnitude")
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Time Frames",
        yaxis_title="Mel Frequency Bins",
        width=800,
        height=400
    )
    
    return fig

def create_prediction_chart(predictions: np.ndarray, labels: list) -> go.Figure:
    """Create a bar chart for genre predictions."""
    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=predictions,
            marker_color=['#1f77b4' if i == np.argmax(predictions) else '#d3d3d3' 
                         for i in range(len(predictions))]
        )
    ])
    
    fig.update_layout(
        title="Genre Prediction Probabilities",
        xaxis_title="Genres",
        yaxis_title="Probability",
        width=800,
        height=400,
        showlegend=False
    )
    
    return fig

def predict_genre(audio_file, model, processor) -> Tuple[np.ndarray, any]:
    """Predict genre for uploaded audio file."""
    if not TORCH_AVAILABLE or model is None or processor is None:
        # Return dummy predictions for demo
        dummy_predictions = np.random.random(len(GENRE_LABELS))
        dummy_predictions = dummy_predictions / dummy_predictions.sum()
        dummy_spectrogram = np.random.random((128, 431))
        return dummy_predictions, dummy_spectrogram
    
    try:
        # Process audio file
        mel_spec = processor.process_file(audio_file)
        
        if mel_spec is None:
            return None, None
        
        # Add batch dimension
        mel_spec_batch = mel_spec.unsqueeze(0)
        
        # Make prediction
        with torch.no_grad():
            logits = model(mel_spec_batch)
            probabilities = torch.softmax(logits, dim=1)
        
        return probabilities.numpy()[0], mel_spec
        
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        return None, None

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎵 Music Genre Classifier</h1>', unsafe_allow_html=True)
    
    if not TORCH_AVAILABLE:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <p style="font-size: 1.2rem; color: #666;">
                🚀 Welcome to the Music Genre Classifier!
            </p>
            <p style="font-size: 1rem; color: #ff6b6b;">
                ⚠️ To use the full functionality, please install dependencies:
            </p>
            <code style="background-color: #f0f0f0; padding: 0.5rem; border-radius: 0.25rem;">
                pip install -r requirements.txt
            </code>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <p style="font-size: 1.2rem; color: #666;">
                Upload an audio file and discover its genre using our CNN-RNN hybrid model!
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🎛️ Settings")
        
        if TORCH_AVAILABLE:
            # Model selection
            model_type = st.selectbox(
                "Model Type",
                ["Simple CNN", "CNN-RNN Hybrid"],
                help="Choose the model architecture for classification"
            )
            
            # Audio settings
            st.markdown("### Audio Settings")
            sample_rate = st.slider("Sample Rate", 16000, 44100, 22050, 1000)
            duration = st.slider("Audio Duration (seconds)", 10, 60, 30, 5)
            
            # Load model and processor
            if st.button("🔄 Load Model"):
                with st.spinner("Loading model..."):
                    st.session_state.model = load_model()
                    st.session_state.processor = load_processor()
                st.success("Model loaded successfully!")
        else:
            st.markdown("### ⚠️ Dependencies Required")
            st.markdown("""
            To use the full functionality:
            1. Install dependencies: `pip install -r requirements.txt`
            2. Restart the app
            3. Load the model
            """)
            
            # Demo mode settings
            st.markdown("### 🎭 Demo Mode")
            st.info("Running in demo mode with dummy predictions")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">📁 Upload Audio File</h2>', unsafe_allow_html=True)
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=['wav', 'mp3', 'flac', 'm4a'],
            help="Supported formats: WAV, MP3, FLAC, M4A"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            temp_path = f"temp_audio.{uploaded_file.name.split('.')[-1]}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Display file info
            st.success(f"✅ File uploaded: {uploaded_file.name}")
            st.info(f"📊 File size: {uploaded_file.size / 1024:.1f} KB")
            
            # Predict button
            if st.button("🎯 Predict Genre", type="primary"):
                if not TORCH_AVAILABLE or st.session_state.model is None:
                    if not TORCH_AVAILABLE:
                        st.info("🎭 Running in demo mode with dummy predictions...")
                    else:
                        st.warning("⚠️ Please load the model first using the sidebar.")
                
                with st.spinner("🎵 Analyzing audio..."):
                    predictions, mel_spec = predict_genre(
                        temp_path, 
                        st.session_state.model, 
                        st.session_state.processor
                    )
                    
                    if predictions is not None:
                        st.session_state.predictions = predictions
                        
                        # Display results
                        st.markdown('<h2 class="sub-header">🎯 Prediction Results</h2>', unsafe_allow_html=True)
                        
                        # Top prediction
                        top_genre_idx = np.argmax(predictions)
                        top_genre = GENRE_LABELS[top_genre_idx]
                        confidence = predictions[top_genre_idx] * 100
                        
                        col_pred1, col_pred2, col_pred3 = st.columns(3)
                        with col_pred1:
                            st.metric("🎵 Predicted Genre", top_genre)
                        with col_pred2:
                            st.metric("📊 Confidence", f"{confidence:.1f}%")
                        with col_pred3:
                            st.metric("🏆 Second Best", 
                                    f"{GENRE_LABELS[np.argsort(predictions)[-2]]} ({predictions[np.argsort(predictions)[-2]]*100:.1f}%)")
                        
                        # Prediction chart
                        st.plotly_chart(create_prediction_chart(predictions, GENRE_LABELS), use_container_width=True)
                        
                        # Spectrogram visualization
                        if mel_spec is not None:
                            st.markdown('<h3 class="sub-header">📈 Audio Spectrogram</h3>', unsafe_allow_html=True)
                            st.plotly_chart(create_spectrogram_plot(mel_spec, "Mel-Spectrogram of Uploaded Audio"), use_container_width=True)
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    with col2:
        st.markdown('<h2 class="sub-header">ℹ️ About</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-container">
            <h4>🎯 How it works:</h4>
            <p>1. Upload an audio file</p>
            <p>2. Convert to mel-spectrogram</p>
            <p>3. Extract features with CNN</p>
            <p>4. Model temporal patterns with RNN</p>
            <p>5. Predict genre probabilities</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-container">
            <h4>🎵 Supported Genres:</h4>
            <p>• Blues • Classical • Country</p>
            <p>• Disco • Hip-Hop • Jazz</p>
            <p>• Metal • Pop • Reggae • Rock</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-container">
            <h4>📋 Model Info:</h4>
            <p><strong>Architecture:</strong> CNN-RNN Hybrid</p>
            <p><strong>Input:</strong> Mel-Spectrograms</p>
            <p><strong>Output:</strong> Genre Probabilities</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Sample audio section
        st.markdown('<h3 class="sub-header">🎧 Sample Audio</h3>', unsafe_allow_html=True)
        st.markdown("""
        <p>Try uploading a 30-second audio clip for best results!</p>
        <p><em>Note: This is a demo model. For production use, train with your own dataset.</em></p>
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        <p>🎵 Music Genre Classification MVP | Built with PyTorch & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
