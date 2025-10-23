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
class ProbLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.3,
        num_gaussians=1,  # start with 1 for stability
        horizon=1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_gaussians = num_gaussians
        self.horizon = horizon

        # LSTM with layer norm
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

        # Separate networks for mu and sigma (critical!)
        self.mu_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, horizon * num_gaussians),
        )

        self.sigma_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, horizon * num_gaussians),
        )

        # Initialize sigma network to predict ~0.1 initially
        nn.init.constant_(self.sigma_net[-1].bias, np.log(0.1))

        if num_gaussians > 1:
            self.pi_net = nn.Linear(hidden_size, horizon * num_gaussians)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.layer_norm(lstm_out[:, -1, :])
        out = self.dropout(out)

        # Predict mean
        mu = self.mu_net(out).view(-1, self.horizon, self.num_gaussians)

        # Predict log_sigma (not log_var) for numerical stability
        log_sigma = self.sigma_net(out).view(-1, self.horizon, self.num_gaussians)
        # Clamp to reasonable range: sigma in [0.01, 1.0]
        log_sigma = torch.clamp(log_sigma, min=np.log(0.01), max=np.log(1.0))

        if self.num_gaussians > 1:
            pi = F.softmax(
                self.pi_net(out).view(-1, self.horizon, self.num_gaussians), dim=-1
            )
        else:
            pi = torch.ones_like(mu)

        return mu, log_sigma, pi
