"""
Demo script to test the music genre classification system.
Creates sample data and demonstrates the functionality.
"""

import os
import numpy as np
import torch
import torchaudio
from utils.audio_processor import AudioProcessor
from models.cnn_rnn_model import create_model


def create_sample_audio_files():
    """Create sample audio files for testing."""
    print("Creating sample audio files...")
    
    # Create genre directories
    genres = ['blues', 'classical', 'rock', 'jazz', 'pop']
    for genre in genres:
        genre_dir = f"data/audio/{genre}"
        os.makedirs(genre_dir, exist_ok=True)
    
    # Generate sample audio files (sine waves with different frequencies)
    sample_rate = 22050
    duration = 3  # 3 seconds for demo
    t = torch.linspace(0, duration, int(sample_rate * duration))
    
    # Create different frequency patterns for different genres
    genre_frequencies = {
        'blues': [220, 330, 440],      # A3, E4, A4
        'classical': [261, 329, 392],  # C4, E4, G4
        'rock': [110, 220, 330],       # A2, A3, E4
        'jazz': [277, 370, 466],       # C#4, F#4, A#4
        'pop': [196, 294, 392]         # G3, D4, G4
    }
    
    for genre, frequencies in genre_frequencies.items():
        # Create a simple chord
        audio = torch.zeros_like(t)
        for freq in frequencies:
            audio += 0.3 * torch.sin(2 * np.pi * freq * t)
        
        # Add some noise to make it more realistic
        audio += 0.1 * torch.randn_like(audio)
        
        # Normalize
        audio = audio / torch.max(torch.abs(audio))
        
        # Save as WAV file
        file_path = f"data/audio/{genre}/sample_{genre}.wav"
        torchaudio.save(file_path, audio.unsqueeze(0), sample_rate)
        print(f"Created: {file_path}")
    
    print("Sample audio files created successfully!")


def test_audio_processing():
    """Test the audio processing pipeline."""
    print("\nTesting audio processing...")
    
    processor = AudioProcessor(sample_rate=22050, duration=3.0)
    
    # Test with a sample file
    test_file = "data/audio/blues/sample_blues.wav"
    if os.path.exists(test_file):
        mel_spec = processor.process_file(test_file)
        if mel_spec is not None:
            print(f"✅ Audio processing successful!")
            print(f"   Spectrogram shape: {mel_spec.shape}")
            print(f"   Expected shape: (128, {int(22050 * 3 / 512)})")
        else:
            print("❌ Audio processing failed!")
    else:
        print("❌ Test file not found!")


def test_model_creation():
    """Test model creation and forward pass."""
    print("\nTesting model creation...")
    
    try:
        # Test simple CNN model
        model = create_model("simple_cnn", num_classes=5)
        print(f"✅ Simple CNN model created successfully!")
        print(f"   Parameters: {sum(p.numel() for p in model.parameters())}")
        
        # Test forward pass
        dummy_input = torch.randn(1, 128, 129)  # 3-second audio
        output = model(dummy_input)
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        
        # Test CNN-RNN model
        model_rnn = create_model("cnn_rnn", num_classes=5)
        print(f"✅ CNN-RNN model created successfully!")
        print(f"   Parameters: {sum(p.numel() for p in model_rnn.parameters())}")
        
        output_rnn = model_rnn(dummy_input)
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output_rnn.shape}")
        
    except Exception as e:
        print(f"❌ Model creation failed: {e}")


def test_prediction():
    """Test prediction pipeline."""
    print("\nTesting prediction pipeline...")
    
    try:
        # Create model and processor
        model = create_model("simple_cnn", num_classes=5)
        processor = AudioProcessor(sample_rate=22050, duration=3.0)
        
        # Test with sample file
        test_file = "data/audio/rock/sample_rock.wav"
        if os.path.exists(test_file):
            mel_spec = processor.process_file(test_file)
            if mel_spec is not None:
                # Add batch dimension
                mel_spec_batch = mel_spec.unsqueeze(0)
                
                # Make prediction
                model.eval()
                with torch.no_grad():
                    logits = model(mel_spec_batch)
                    probabilities = torch.softmax(logits, dim=1)
                
                genres = ['blues', 'classical', 'rock', 'jazz', 'pop']
                pred_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, pred_idx].item()
                
                print(f"✅ Prediction successful!")
                print(f"   Predicted genre: {genres[pred_idx]}")
                print(f"   Confidence: {confidence:.2%}")
                print(f"   All probabilities: {[f'{p:.2%}' for p in probabilities[0]]}")
            else:
                print("❌ Audio processing failed!")
        else:
            print("❌ Test file not found!")
            
    except Exception as e:
        print(f"❌ Prediction failed: {e}")


def main():
    """Run all demo tests."""
    print("🎵 Music Genre Classification Demo")
    print("=" * 50)
    
    # Create sample data
    create_sample_audio_files()
    
    # Test components
    test_audio_processing()
    test_model_creation()
    test_prediction()
    
    print("\n" + "=" * 50)
    print("🎉 Demo completed!")
    print("\nNext steps:")
    print("1. Run 'streamlit run app.py' to launch the web interface")
    print("2. Or run 'python train.py' to train a model on your data")
    print("3. Place your own audio files in data/audio/[genre]/ folders")


if __name__ == "__main__":
    main()
