"""Run one encoder/decoder + cross-attention optimization step on real windows.

This is an environment/shape smoke check, not a trained forecasting model.
"""
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn

from task2_preprocessing_khoinguyen import prepare


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepared = prepare()
    batch = prepared.windows["train"]
    X = torch.from_numpy(batch["X"][:16]).to(device)
    future = torch.from_numpy(batch["future_calendar"][:16]).to(device)
    y = torch.from_numpy(batch["y"][:16]).to(device)
    encoder = nn.LSTM(5, 32, batch_first=True).to(device)
    decoder = nn.LSTM(4, 32, batch_first=True).to(device)
    attention = nn.MultiheadAttention(32, 4, batch_first=True).to(device)
    head = nn.Linear(64, 1).to(device)
    parameters = [p for module in [encoder, decoder, attention, head] for p in module.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    optimizer.zero_grad()
    memory, state = encoder(X)
    queries, _ = decoder(future, state)
    context, weights = attention(queries, memory, memory)
    prediction = head(torch.cat([queries, context], dim=-1))
    loss = nn.functional.mse_loss(prediction, y)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    optimizer.step()
    assert prediction.shape == y.shape == (16, 5, 1)
    assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-6)
    if device.type == "cuda":
        torch.cuda.synchronize()
    result = {
        "python": platform.python_version(), "executable": sys.executable,
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "torch": torch.__version__, "CUDA_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "prediction_shape": list(prediction.shape), "attention_shape": list(weights.shape),
        "finite_loss": float(loss.detach().cpu()), "backward_and_optimizer_step": "passed",
    }
    output = Path(__file__).resolve().parents[1] / "outputs/task2_khoinguyen/environment_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
