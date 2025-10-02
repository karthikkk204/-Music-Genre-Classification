"""
Audio processing utilities for music genre classification.
Handles audio loading, preprocessing, and spectrogram generation.
"""

import os
import torch
import torchaudio
import librosa
import numpy as np
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt


class AudioProcessor:
    """Handles audio preprocessing and spectrogram generation."""
    
    def __init__(
        self,
        sample_rate: int = 22050,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        duration: float = 30.0
    ):
        """
        Initialize audio processor.
        
        Args:
            sample_rate: Target sample rate for audio
            n_mels: Number of mel filter banks
            n_fft: FFT window size
            hop_length: Number of samples between successive frames
            duration: Duration of audio clips in seconds
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.duration = duration
        self.target_length = int(sample_rate * duration)
        
    def load_audio(self, file_path: str) -> torch.Tensor:
        """
        Load audio file and convert to tensor.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Audio tensor of shape (1, samples)
        """
        try:
            # Load audio using torchaudio
            waveform, sr = torchaudio.load(file_path)
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Resample if necessary
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            return waveform
            
        except Exception as e:
            print(f"Error loading audio file {file_path}: {e}")
            return None
    
    def preprocess_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Preprocess audio waveform (trim/pad to target length).
        
        Args:
            waveform: Input audio tensor
            
        Returns:
            Preprocessed audio tensor
        """
        if waveform is None:
            return None
            
        # Trim or pad to target length
        if waveform.shape[1] > self.target_length:
            # Random crop for training, center crop for inference
            start = torch.randint(0, waveform.shape[1] - self.target_length + 1, (1,)).item()
            waveform = waveform[:, start:start + self.target_length]
        elif waveform.shape[1] < self.target_length:
            # Pad with zeros
            pad_length = self.target_length - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_length))
        
        return waveform
    
    def create_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Create mel-spectrogram from audio waveform.
        
        Args:
            waveform: Input audio tensor
            
        Returns:
            Mel-spectrogram tensor of shape (n_mels, time_frames)
        """
        if waveform is None:
            return None
            
        # Create mel-spectrogram transform
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            power=2.0
        )
        
        # Generate mel-spectrogram
        mel_spec = mel_transform(waveform)
        
        # Convert to log scale
        mel_spec = torch.log(mel_spec + 1e-8)
        
        return mel_spec.squeeze(0)  # Remove channel dimension
    
    def process_file(self, file_path: str) -> Optional[torch.Tensor]:
        """
        Complete processing pipeline for a single audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Mel-spectrogram tensor or None if processing failed
        """
        # Load audio
        waveform = self.load_audio(file_path)
        if waveform is None:
            return None
        
        # Preprocess
        waveform = self.preprocess_audio(waveform)
        if waveform is None:
            return None
        
        # Create mel-spectrogram
        mel_spec = self.create_mel_spectrogram(waveform)
        
        return mel_spec
    
    def visualize_spectrogram(self, mel_spec: torch.Tensor, title: str = "Mel-Spectrogram"):
        """
        Visualize mel-spectrogram.
        
        Args:
            mel_spec: Mel-spectrogram tensor
            title: Plot title
        """
        plt.figure(figsize=(12, 6))
        plt.imshow(mel_spec.numpy(), aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='Log Magnitude')
        plt.title(title)
        plt.xlabel('Time Frames')
        plt.ylabel('Mel Frequency Bins')
        plt.tight_layout()
        plt.show()


def create_sample_data_structure():
    """Create sample data structure for testing."""
    sample_genres = ['pop', 'rock', 'jazz', 'classical', 'hip_hop']
    
    for genre in sample_genres:
        genre_dir = f"data/audio/{genre}"
        os.makedirs(genre_dir, exist_ok=True)
        print(f"Created directory: {genre_dir}")
    
    print("\nSample data structure created!")
    print("Place your audio files in the respective genre folders.")
    print("Supported formats: WAV, MP3, FLAC")


if __name__ == "__main__":
    # Create sample data structure
    create_sample_data_structure()
    
    # Example usage
    processor = AudioProcessor()
    print(f"Audio processor initialized with:")
    print(f"  Sample rate: {processor.sample_rate}")
    print(f"  Mel bins: {processor.n_mels}")
    print(f"  Duration: {processor.duration}s")
