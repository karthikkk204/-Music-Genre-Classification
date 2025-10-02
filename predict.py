"""
Command-line inference script for music genre classification.
"""

import argparse
import torch
import os
from utils.audio_processor import AudioProcessor
from models.cnn_rnn_model import create_model


def load_trained_model(model_path: str):
    """Load a trained model from file."""
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found!")
        return None, None
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Create model
        model = create_model(
            model_type=checkpoint.get('model_type', 'simple_cnn'),
            num_classes=checkpoint.get('num_classes', 10)
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Get genre mappings
        genre_to_idx = checkpoint.get('genre_to_idx', {})
        idx_to_genre = checkpoint.get('idx_to_genre', {})
        
        return model, idx_to_genre
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None


def predict_genre(audio_path: str, model, processor, idx_to_genre):
    """Predict genre for a single audio file."""
    print(f"Processing: {audio_path}")
    
    # Process audio
    mel_spec = processor.process_file(audio_path)
    if mel_spec is None:
        print("Failed to process audio file!")
        return None
    
    # Add batch dimension
    mel_spec_batch = mel_spec.unsqueeze(0)
    
    # Make prediction
    with torch.no_grad():
        logits = model(mel_spec_batch)
        probabilities = torch.softmax(logits, dim=1)
    
    # Get results
    pred_idx = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0, pred_idx].item()
    
    # Get genre name
    if idx_to_genre:
        predicted_genre = idx_to_genre.get(pred_idx, f"Genre_{pred_idx}")
    else:
        # Default genre names
        default_genres = [
            "Blues", "Classical", "Country", "Disco", "Hip-Hop",
            "Jazz", "Metal", "Pop", "Reggae", "Rock"
        ]
        predicted_genre = default_genres[pred_idx] if pred_idx < len(default_genres) else f"Genre_{pred_idx}"
    
    return {
        'predicted_genre': predicted_genre,
        'confidence': confidence,
        'all_probabilities': probabilities[0].numpy(),
        'spectrogram_shape': mel_spec.shape
    }


def main():
    """Main function for command-line inference."""
    parser = argparse.ArgumentParser(description='Music Genre Classification Inference')
    parser.add_argument('--audio_path', type=str, required=True,
                       help='Path to audio file')
    parser.add_argument('--model_path', type=str, default='models/trained_model.pth',
                       help='Path to trained model file')
    parser.add_argument('--sample_rate', type=int, default=22050,
                       help='Sample rate for audio processing')
    parser.add_argument('--duration', type=float, default=30.0,
                       help='Duration of audio clips in seconds')
    parser.add_argument('--verbose', action='store_true',
                       help='Show detailed output')
    
    args = parser.parse_args()
    
    # Check if audio file exists
    if not os.path.exists(args.audio_path):
        print(f"Audio file {args.audio_path} not found!")
        return
    
    print("🎵 Music Genre Classification")
    print("=" * 40)
    
    # Load model
    print("Loading model...")
    model, idx_to_genre = load_trained_model(args.model_path)
    if model is None:
        print("Using demo model (not trained)...")
        model = create_model("simple_cnn", num_classes=10)
        idx_to_genre = None
    
    # Initialize processor
    processor = AudioProcessor(
        sample_rate=args.sample_rate,
        duration=args.duration
    )
    
    # Make prediction
    result = predict_genre(args.audio_path, model, processor, idx_to_genre)
    
    if result is None:
        return
    
    # Display results
    print(f"\n🎯 Results:")
    print(f"   Predicted Genre: {result['predicted_genre']}")
    print(f"   Confidence: {result['confidence']:.2%}")
    print(f"   Spectrogram Shape: {result['spectrogram_shape']}")
    
    if args.verbose:
        print(f"\n📊 All Probabilities:")
        default_genres = [
            "Blues", "Classical", "Country", "Disco", "Hip-Hop",
            "Jazz", "Metal", "Pop", "Reggae", "Rock"
        ]
        
        for i, prob in enumerate(result['all_probabilities']):
            genre_name = default_genres[i] if i < len(default_genres) else f"Genre_{i}"
            print(f"   {genre_name}: {prob:.2%}")


if __name__ == "__main__":
    main()
