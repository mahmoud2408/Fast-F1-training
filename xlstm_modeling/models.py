"""Adapt official xLSTM blocks to one-step telemetry forecasts."""

import torch
from torch import nn
from xlstm import (
    FeedForwardConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
)

NUM_HEADS = 4
BLOCK_LAYOUTS = {
    "slstm": ["slstm"],
    "mlstm": ["mlstm"],
    "xlstm": ["mlstm", "slstm"],
}


class ExtendedSpeedLSTM(nn.Module):
    def __init__(self, feature_count: int, hidden_size: int, config: xLSTMBlockStackConfig):
        super().__init__()
        self.input_projection = nn.Linear(feature_count, hidden_size)
        self.backbone = xLSTMBlockStack(config)
        self.head = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        states = self.backbone(self.input_projection(history))
        speed_correction = self.head(states[:, -1]).squeeze(-1)
        return history[:, -1, 0] + speed_correction


def build_xlstm(
    name: str, feature_count: int, hidden_size: int, lookback: int,
) -> tuple[ExtendedSpeedLSTM, dict]:
    blocks = BLOCK_LAYOUTS[name]
    if hidden_size < NUM_HEADS or hidden_size % NUM_HEADS:
        raise ValueError(f"--hidden-size must be a positive multiple of {NUM_HEADS}.")

    mlstm = None
    if "mlstm" in blocks:
        mlstm = mLSTMBlockConfig(mlstm=mLSTMLayerConfig(
            conv1d_kernel_size=4, qkv_proj_blocksize=4, num_heads=NUM_HEADS,
        ))

    slstm = None
    if "slstm" in blocks:
        slstm = sLSTMBlockConfig(
            slstm=sLSTMLayerConfig(
                backend="vanilla",
                dtype="float32",
                num_heads=NUM_HEADS,
                conv1d_kernel_size=4,
                bias_init="powerlaw_blockdependent",
            ),
            feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"),
        )

    config = xLSTMBlockStackConfig(
        mlstm_block=mlstm,
        slstm_block=slstm,
        num_blocks=len(blocks),
        slstm_at=[index for index, block in enumerate(blocks) if block == "slstm"],
        context_length=lookback,
        embedding_dim=hidden_size,
    )
    model = ExtendedSpeedLSTM(feature_count, hidden_size, config)
    return model, {"blocks": blocks, "num_heads": NUM_HEADS}
