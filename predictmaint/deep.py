"""Torch is imported only for deep learning. CPU default; MPS optional."""
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

class Regressor(nn.Module):
    def __init__(self, kind, n_features, window):
        super().__init__()
        self.kind = kind
        if kind in ("lstm", "gru"):
            cls = nn.LSTM if kind == "lstm" else nn.GRU
            self.encoder = cls(n_features, 48, batch_first=True)
            self.head = nn.Linear(48, 1)
        elif kind == "cnn":
            self.encoder = nn.Sequential(nn.Conv1d(n_features, 48, 5, padding=2), nn.ReLU(),
                                         nn.Conv1d(48, 48, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
            self.head = nn.Linear(48, 1)
        elif kind == "transformer":
            self.projection = nn.Linear(n_features, 48)
            self.position = nn.Parameter(torch.zeros(1, window, 48))
            layer = nn.TransformerEncoderLayer(48, 4, 96, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2)
            self.head = nn.Linear(48, 1)
        else:
            raise ValueError(kind)
    def forward(self, x):
        if self.kind in ("lstm", "gru"):
            x = self.encoder(x)[0][:, -1]
        elif self.kind == "cnn":
            x = self.encoder(x.transpose(1, 2)).squeeze(-1)
        else:
            x = self.encoder(self.projection(x) + self.position[:, :x.shape[1]])[:, -1]
        return self.head(x).squeeze(-1)

def predict(model, x, device="cpu", batch=256):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.as_tensor(a, dtype=torch.float32, device=device)).cpu().numpy()
                               for a in np.array_split(x, max(1, int(np.ceil(len(x)/batch))))])

def fit(kind, x, y, vx, vy, config, device):
    torch.manual_seed(config["seed"])
    model = Regressor(kind, x.shape[-1], x.shape[1]).to(device)
    scale = max(1., float(np.max(y)))
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy((y/scale).astype(np.float32))),
                        batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(config["seed"]))
    opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.MSELoss()
    best, state, history, stale = float("inf"), None, [], 0
    for epoch in range(config["epochs"]):
        model.train()
        total = 0.
        for a, b in loader:
            opt.zero_grad()
            loss = loss_fn(model(a.to(device)), b.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.item()*len(a)
        rmse = float(np.sqrt(np.mean((np.maximum(0, predict(model, vx, device)*scale)-vy)**2)))
        history.append({"epoch": epoch+1, "train_mse_scaled": total/len(x), "val_rmse": rmse})
        print(f"  {kind} epoch {epoch+1}: validation RMSE={rmse:.3f}", flush=True)
        if rmse < best:
            best, state, stale = rmse, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= config["patience"]:
                break
    if state is None:
        raise RuntimeError("Training failed: no finite validation score")
    model.load_state_dict(state)
    model.to("cpu")
    return model, scale, history
