import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple

CARD_GRID_SHAPE = (6, 4, 14)
CARD_GRID_DIM = 6 * 4 * 14  # 336


class HybridPokerQNet(nn.Module):
    """Combines a 3D Card Tensor CNN branch with a Tabular/History MLP branch."""

    def __init__(
        self,
        tabular_dim: int,
        action_dim: int,
        hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        self.tabular_dim = int(tabular_dim)
        self.action_dim = int(action_dim)

        if hidden_dims is None:
            hidden_dims = [128, 128]

        # Card tensor shape: (B, 6, 4, 14) -> channels=(hole, flop, turn, river, all, board)
        self.conv_rank = nn.Conv2d(6, 16, kernel_size=(4, 1))   # -> (B, 16, 1, 14)
        self.conv_suit = nn.Conv2d(6, 16, kernel_size=(1, 5))   # -> (B, 16, 4, 10)
        self.conv_both = nn.Conv2d(6, 16, kernel_size=(4, 5))   # -> (B, 16, 1, 10)

        card_flat_dim = (16 * 1 * 14) + (16 * 4 * 10) + (16 * 1 * 10)  # 224 + 640 + 160 = 1024
        self.card_proj = nn.Sequential(
            nn.Linear(card_flat_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

        self.tab_proj = nn.Sequential(
            nn.Linear(tabular_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

        layers: list[nn.Module] = []
        prev_dim = 256  # 128 (card) + 128 (tabular/history)
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, action_dim))
        self.head = nn.Sequential(*layers)

    def forward(
            self, 
            x: torch.Tensor,
            tab_features: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:

        if tab_features is None:
            expected_dim = CARD_GRID_DIM + self.tabular_dim
            if x.ndim != 2 or x.shape[1] != expected_dim:
                raise RuntimeError(
                    f"Expected flat hybrid input of shape (B, {expected_dim}), got {tuple(x.shape)}"
                )
            # Unpack flat vector: first 336 floats are (6, 4, 14) card tensor
            card_grid = x[:, :CARD_GRID_DIM].view(-1, *CARD_GRID_SHAPE)
            tab_features = x[:, CARD_GRID_DIM:]
        else:
            if x.ndim == 2 and x.shape[1] == CARD_GRID_DIM:
                card_grid = x.reshape(-1, *CARD_GRID_SHAPE)
            else:
                card_grid = x
            if tab_features.ndim != 2 or tab_features.shape[1] != self.tabular_dim:
                raise RuntimeError(
                    f"Expected tab_features of shape (B, {self.tabular_dim}), got {tuple(tab_features.shape)}"
                )

        c_rank = torch.relu(self.conv_rank(card_grid)).flatten(1)
        c_suit = torch.relu(self.conv_suit(card_grid)).flatten(1)
        c_both = torch.relu(self.conv_both(card_grid)).flatten(1)

        card_emb = self.card_proj(torch.cat([c_rank, c_suit, c_both], dim=1))
        tab_emb = self.tab_proj(tab_features)

        fused = torch.cat([card_emb, tab_emb], dim=1)
        return self.head(fused)
