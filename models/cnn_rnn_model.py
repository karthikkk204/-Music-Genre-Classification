"""
CNN-RNN hybrid model for music genre classification.
Combines spatial feature extraction (CNN) with temporal modeling (RNN).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CNNFeatureExtractor(nn.Module):
    """CNN for extracting spatial features from spectrograms."""
    
    def __init__(self, input_channels: int = 1, feature_dim: int = 256):
        super(CNNFeatureExtractor, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Feature projection
        self.feature_proj = nn.Linear(256, feature_dim)
        
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CNN.
        
        Args:
            x: Input spectrogram tensor of shape (batch, channels, height, width)
            
        Returns:
            Feature tensor of shape (batch, feature_dim)
        """
        # Add channel dimension if needed
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Convolutional layers with ReLU and pooling
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        
        # Global average pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        # Feature projection
        x = self.feature_proj(x)
        x = self.dropout(x)
        
        return x


class CNNRNNModel(nn.Module):
    """Hybrid CNN-RNN model for music genre classification."""
    
    def __init__(
        self,
        input_height: int = 128,  # Mel bins
        input_width: int = 431,   # Time frames for 30s audio
        num_classes: int = 10,
        cnn_feature_dim: int = 256,
        rnn_hidden_dim: int = 128,
        rnn_num_layers: int = 2,
        rnn_dropout: float = 0.3
    ):
        super(CNNRNNModel, self).__init__()
        
        self.input_height = input_height
        self.input_width = input_width
        self.num_classes = num_classes
        self.cnn_feature_dim = cnn_feature_dim
        
        # CNN feature extractor
        self.cnn_extractor = CNNFeatureExtractor(
            input_channels=1,
            feature_dim=cnn_feature_dim
        )
        
        # RNN for temporal modeling
        self.rnn = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=rnn_num_layers,
            dropout=rnn_dropout if rnn_num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(rnn_hidden_dim * 2, 128),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CNN-RNN model.
        
        Args:
            x: Input spectrogram tensor of shape (batch, height, width)
            
        Returns:
            Classification logits of shape (batch, num_classes)
        """
        batch_size = x.size(0)
        
        # Process each time frame through CNN
        # Reshape to process frames individually
        x = x.view(batch_size, self.input_height, self.input_width)
        
        # Extract features for each time frame
        frame_features = []
        for i in range(self.input_width):
            frame = x[:, :, i].unsqueeze(-1)  # (batch, height, 1)
            frame = frame.unsqueeze(1)  # (batch, 1, height, 1)
            features = self.cnn_extractor(frame)  # (batch, feature_dim)
            frame_features.append(features)
        
        # Stack features into sequence
        sequence = torch.stack(frame_features, dim=1)  # (batch, time, feature_dim)
        
        # Process through RNN
        rnn_out, _ = self.rnn(sequence)  # (batch, time, hidden_dim * 2)
        
        # Use the last output for classification
        last_output = rnn_out[:, -1, :]  # (batch, hidden_dim * 2)
        
        # Classification
        logits = self.classifier(last_output)
        
        return logits
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get prediction probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
        return probabilities


class SimpleCNNModel(nn.Module):
    """Simplified CNN model for quick testing."""
    
    def __init__(self, num_classes: int = 10, input_height: int = 128, input_width: int = 431):
        super(SimpleCNNModel, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Calculate the size after convolutions and pooling
        # After 3 pooling operations: (128, 431) -> (16, 54) -> (128 channels)
        self.fc_input_size = self._calculate_fc_input_size(input_height, input_width)
        
        self.fc1 = nn.Linear(self.fc_input_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
    def _calculate_fc_input_size(self, height: int, width: int) -> int:
        """Calculate the input size for the first fully connected layer."""
        # Simulate forward pass to get the size
        x = torch.zeros(1, 1, height, width)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        return x.view(1, -1).size(1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through simplified CNN."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Store original batch size
        batch_size = x.size(0)
        
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        # Flatten and check if we need to adjust the first FC layer
        x_flat = x.view(batch_size, -1)
        
        # If the input size doesn't match, create a new FC layer
        if x_flat.size(1) != self.fc1.in_features:
            # Create new FC layers with correct input size
            self.fc1 = nn.Linear(x_flat.size(1), 256).to(x.device)
            self.fc2 = nn.Linear(256, 128).to(x.device)
            self.fc3 = nn.Linear(128, self.fc3.out_features).to(x.device)
        
        x = self.dropout(F.relu(self.fc1(x_flat)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x


def create_model(model_type: str = "cnn_rnn", num_classes: int = 10, **kwargs) -> nn.Module:
    """
    Factory function to create different model types.
    
    Args:
        model_type: Type of model to create ("cnn_rnn" or "simple_cnn")
        num_classes: Number of output classes
        **kwargs: Additional model parameters
        
    Returns:
        PyTorch model
    """
    if model_type == "cnn_rnn":
        return CNNRNNModel(num_classes=num_classes, **kwargs)
    elif model_type == "simple_cnn":
        # Default input dimensions for 30-second audio at 22050 Hz
        input_height = kwargs.get('input_height', 128)  # Mel bins
        input_width = kwargs.get('input_width', 431)    # Time frames
        return SimpleCNNModel(num_classes=num_classes, input_height=input_height, input_width=input_width)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test model creation
    model = create_model("cnn_rnn", num_classes=10)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test forward pass
    dummy_input = torch.randn(2, 128, 431)  # Batch of 2 spectrograms
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
