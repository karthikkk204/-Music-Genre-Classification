"""
Training script for music genre classification model.
This is a simplified training script for demonstration purposes.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from utils.audio_processor import AudioProcessor
from models.cnn_rnn_model import create_model


class MusicDataset(Dataset):
    """Dataset class for music genre classification."""
    
    def __init__(self, data_dir: str, processor: AudioProcessor, genres: list = None):
        """
        Initialize dataset.
        
        Args:
            data_dir: Directory containing genre subdirectories
            processor: Audio processor instance
            genres: List of genre names (if None, auto-detect)
        """
        self.data_dir = data_dir
        self.processor = processor
        self.samples = []
        self.labels = []
        
        if genres is None:
            # Auto-detect genres from directory structure
            genres = [d for d in os.listdir(data_dir) 
                     if os.path.isdir(os.path.join(data_dir, d))]
        
        self.genre_to_idx = {genre: idx for idx, genre in enumerate(genres)}
        self.idx_to_genre = {idx: genre for genre, idx in self.genre_to_idx.items()}
        
        # Load samples
        self._load_samples()
        
    def _load_samples(self):
        """Load all audio samples and their labels."""
        print("Loading audio samples...")
        
        for genre in self.genre_to_idx.keys():
            genre_dir = os.path.join(self.data_dir, genre)
            if not os.path.exists(genre_dir):
                continue
                
            for filename in os.listdir(genre_dir):
                if filename.lower().endswith(('.wav', '.mp3', '.flac', '.m4a')):
                    file_path = os.path.join(genre_dir, filename)
                    
                    # Process audio file
                    mel_spec = self.processor.process_file(file_path)
                    
                    if mel_spec is not None:
                        self.samples.append(mel_spec)
                        self.labels.append(self.genre_to_idx[genre])
        
        print(f"Loaded {len(self.samples)} samples across {len(self.genre_to_idx)} genres")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train model for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch_idx, (data, target) in enumerate(progress_bar):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    return total_loss / len(dataloader), 100. * correct / total


def validate_epoch(model, dataloader, criterion, device):
    """Validate model for one epoch."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in tqdm(dataloader, desc="Validation"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    return total_loss / len(dataloader), 100. * correct / total, all_predictions, all_targets


def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    """Plot training history."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(train_losses, label='Training Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(train_accs, label='Training Accuracy')
    ax2.plot(val_accs, label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()


def main():
    """Main training function."""
    # Configuration
    config = {
        'data_dir': 'data/audio',
        'batch_size': 16,
        'learning_rate': 0.001,
        'num_epochs': 10,
        'model_type': 'simple_cnn',  # Use simple CNN for demo
        'num_classes': 10,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print(f"Using device: {config['device']}")
    
    # Initialize audio processor
    processor = AudioProcessor()
    
    # Check if data directory exists
    if not os.path.exists(config['data_dir']):
        print(f"Data directory {config['data_dir']} not found!")
        print("Please create the directory structure and add audio files.")
        print("Expected structure:")
        print("data/audio/")
        print("├── genre1/")
        print("│   ├── track1.wav")
        print("│   └── track2.wav")
        print("└── genre2/")
        print("    ├── track1.wav")
        print("    └── track2.wav")
        return
    
    # Create dataset
    try:
        dataset = MusicDataset(config['data_dir'], processor)
        
        if len(dataset) == 0:
            print("No audio files found in the dataset!")
            return
            
    except Exception as e:
        print(f"Error creating dataset: {e}")
        return
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False
    )
    
    # Create model
    model = create_model(
        model_type=config['model_type'],
        num_classes=config['num_classes'],
        input_height=128,  # Mel bins
        input_width=431    # Time frames for 30s audio
    ).to(config['device'])
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training history
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    # Training loop
    print("Starting training...")
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, config['device']
        )
        
        # Validate
        val_loss, val_acc, val_preds, val_targets = validate_epoch(
            model, val_loader, criterion, config['device']
        )
        
        # Update scheduler
        scheduler.step()
        
        # Store history
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_type': config['model_type'],
        'num_classes': config['num_classes'],
        'genre_to_idx': dataset.genre_to_idx,
        'idx_to_genre': dataset.idx_to_genre
    }, 'models/trained_model.pth')
    
    print("\nModel saved to models/trained_model.pth")
    
    # Plot training history
    plot_training_history(train_losses, val_losses, train_accs, val_accs)
    
    # Plot confusion matrix
    class_names = list(dataset.genre_to_idx.keys())
    plot_confusion_matrix(val_targets, val_preds, class_names)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(val_targets, val_preds, target_names=class_names))


if __name__ == "__main__":
    main()
