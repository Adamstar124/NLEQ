import argparse
import csv
import os
import random
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from data.seisbench_datamodule import SeisBenchConfig, build_dataloader
from models.blocks.linear_attn import LinearAttentionMemory


class ConvAttnNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        dropout: float,
        dim_qk: int,
        dim_v: int,
    ):
        super().__init__()
        layers = []
        channels = in_channels
        for _ in range(num_layers):
            layers.append(nn.Conv1d(channels, hidden_channels, kernel_size=5, padding=2))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            channels = hidden_channels
        self.encoder = nn.Sequential(*layers)
        self.memory = LinearAttentionMemory(dim=hidden_channels, dim_qk=dim_qk, dim_v=dim_v)
        self.head = nn.Linear(dim_v, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = x.transpose(1, 2)  # [B, T, D]
        x = self.memory(x)
        x = self.head(x)
        return x.transpose(1, 2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_device(cfg_device: str) -> torch.device:
    if cfg_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg_device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    device = build_device(cfg.get("device", "auto"))

    data_cfg = cfg["data"]
    dataloader = build_dataloader(
        SeisBenchConfig(
            dataset=data_cfg["dataset"],
            split=data_cfg["split"],
            batch_size=data_cfg["batch_size"],
            num_workers=data_cfg["num_workers"],
            shuffle=data_cfg["shuffle"],
            window_length=data_cfg["window_length"],
            channels=data_cfg["channels"],
            phases=tuple(data_cfg["phases"]),
            limit_samples=data_cfg["limit_samples"],
            labeller=data_cfg.get("labeller", {}),
        )
    )

    model_cfg = cfg["model"]
    model = ConvAttnNet(
        in_channels=model_cfg["in_channels"],
        hidden_channels=model_cfg["hidden_channels"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        dim_qk=model_cfg["dim_qk"],
        dim_v=model_cfg["dim_v"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg["optim"]["lr"],
        weight_decay=cfg["optim"]["weight_decay"],
    )

    checkpoint_dir = cfg.get("checkpoint_dir", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    log_path = cfg.get("log_path", "logs/debug_loss.csv")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(log_file)
    csv_writer.writerow(["iter", "loss"])

    model.train()
    data_iter = iter(dataloader)
    for step in range(cfg.get("iterations", 5)):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        waveform = batch["waveform"].to(device)
        targets = batch["targets"].to(device)

        logits = model(waveform)
        min_t = min(logits.shape[-1], targets.shape[-1])
        logits = logits[..., :min_t]
        targets = targets[..., :min_t]

        loss = criterion(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 0:
            print(f"waveform shape: {tuple(waveform.shape)}")
            print(f"targets shape: {tuple(targets.shape)}")

        if step % cfg.get("log_every", 1) == 0:
            print(f"iter {step}: loss {loss.item():.6f}")
            csv_writer.writerow([step, f"{loss.item():.6f}"])
            log_file.flush()

    ckpt_path = os.path.join(checkpoint_dir, "debug_last.pt")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "iterations": cfg.get("iterations", 5),
            "config": cfg,
        },
        ckpt_path,
    )
    log_file.close()
    print(f"checkpoint saved: {ckpt_path}")


if __name__ == "__main__":
    main()
