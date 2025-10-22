import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch.nn.functional as F

# dataset wrapper
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# lstm model
class SmartProbLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        num_gaussians=3,
        horizon=1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_gaussians = num_gaussians
        self.horizon = horizon

        # LSTM backbone
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Multihead attention on LSTM outputs
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=4, batch_first=True
        )

        self.dropout_layer = nn.Dropout(dropout)

        # Mixture Density outputs
        self.mu_fc = nn.Linear(hidden_size, horizon * num_gaussians)
        self.log_var_fc = nn.Linear(hidden_size, horizon * num_gaussians)
        self.pi_fc = nn.Linear(hidden_size, horizon * num_gaussians)

    def forward(self, x):
        """
        x: [batch, seq_len, features]
        Returns: mu, log_var, pi of shape [batch, horizon, num_gaussians]
        """
        lstm_out, _ = self.lstm(x)  # [batch, seq_len, hidden]
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out)
        out = self.dropout_layer(attn_out[:, -1, :])  # last timestep

        # raw outputs
        mu = self.mu_fc(out)
        log_var = self.log_var_fc(out)
        pi = self.pi_fc(out)

        # reshape to [batch, horizon, num_gaussians]
        mu = mu.view(-1, self.horizon, self.num_gaussians)
        log_var = log_var.view(-1, self.horizon, self.num_gaussians)
        pi = F.softmax(pi.view(-1, self.horizon, self.num_gaussians), dim=-1)

        return mu, log_var, pi
