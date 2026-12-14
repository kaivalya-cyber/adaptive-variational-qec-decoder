"""Learned classical decoder baselines.

Implements MLP, CNN, and Recurrent (GRU) decoders using PyTorch.
These serve as classical ML baselines for comparison against variational decoders.

Supports Section IV.D: Baselines.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class BasePyTorchDecoder(nn.Module):
    """Base class for PyTorch-based decoders."""
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")

    def train_decoder(
        self, 
        syndrome_data: np.ndarray, 
        error_data: np.ndarray,
        batch_size: int = 16,
        epochs: int = 300,
        patience: int = 30
    ) -> None:
        """Train the model with early stopping."""
        self.to(self.device)
        self.train()
        
        # Format data based on expected input shape
        X = self._format_input(syndrome_data)
        Y = torch.tensor(error_data, dtype=torch.float32)
        
        # Simple train/val split (80/20)
        split_idx = int(0.8 * len(X))
        train_dataset = TensorDataset(X[:split_idx], Y[:split_idx])
        val_dataset = TensorDataset(X[split_idx:], Y[split_idx:])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.parameters(), lr=1e-3)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            self.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                out = self(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * batch_x.size(0)
                
            train_loss /= len(train_dataset)
            
            self.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    out = self(batch_x)
                    val_loss += criterion(out, batch_y).item() * batch_x.size(0)
            val_loss /= len(val_dataset)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}. Best Val Loss: {best_val_loss:.4f}")
                break
                
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
                import gc
                gc.collect()

    def decode(self, syndrome_history: np.ndarray) -> np.ndarray:
        """Decode a single syndrome history into a correction."""
        self.eval()
        with torch.no_grad():
            x = self._format_input(syndrome_history[None, ...]).to(self.device)
            out = self(x).cpu().numpy()[0]
        # Binarize output probability
        correction = (out > 0.5).astype(int)
        return correction

    def _format_input(self, data: np.ndarray) -> torch.Tensor:
        """Format input numpy array to expected torch tensor shape."""
        raise NotImplementedError


class MLPDecoder(BasePyTorchDecoder):
    """MLP baseline decoder. Input is flattened syndrome history."""
    def __init__(self, n_rounds: int, n_stabilizers: int, n_qubits: int):
        super().__init__()
        self.input_dim = n_rounds * n_stabilizers
        self.n_qubits = n_qubits
        
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, self.n_qubits),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
        
    def _format_input(self, data: np.ndarray) -> torch.Tensor:
        # data shape: (batch, n_rounds, n_stabilizers)
        flat_data = data.reshape(data.shape[0], -1)
        return torch.tensor(flat_data, dtype=torch.float32)


class CNNDecoder(BasePyTorchDecoder):
    """CNN baseline decoder. Input is treated as a 2D image (1, n_rounds, n_stabilizers)."""
    def __init__(self, n_rounds: int, n_stabilizers: int, n_qubits: int):
        super().__init__()
        self.n_qubits = n_qubits
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * n_rounds * n_stabilizers, 128),
            nn.ReLU(),
            nn.Linear(128, self.n_qubits),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
        
    def _format_input(self, data: np.ndarray) -> torch.Tensor:
        # data shape: (batch, n_rounds, n_stabilizers)
        # Add channel dimension: (batch, 1, n_rounds, n_stabilizers)
        img_data = np.expand_dims(data, axis=1)
        return torch.tensor(img_data, dtype=torch.float32)


class RecurrentDecoder(BasePyTorchDecoder):
    """RNN baseline decoder. Input is fed round by round to a GRU."""
    def __init__(self, n_rounds: int, n_stabilizers: int, n_qubits: int):
        super().__init__()
        self.n_qubits = n_qubits
        
        self.gru = nn.GRU(
            input_size=n_stabilizers, 
            hidden_size=64, 
            num_layers=2, 
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(64, self.n_qubits),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, features)
        out, _ = self.gru(x)
        # Take the output of the last time step
        last_out = out[:, -1, :]
        return self.fc(last_out)
        
    def _format_input(self, data: np.ndarray) -> torch.Tensor:
        # data shape: (batch, n_rounds, n_stabilizers) -> matches GRU expected input
        return torch.tensor(data, dtype=torch.float32)

