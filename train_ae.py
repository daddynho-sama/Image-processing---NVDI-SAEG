import os
import glob
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ----------------------
# Config
# ----------------------
class CFG:
    train_dir = "data/train"  # folder with *.npy files shaped (T, C, H, W)
    val_dir   = "data/val"    # same structure for validation
    use_masks = True           # if True, will look for *_mask.npy files
    batch_size = 4
    epochs = 20
    lr = 1e-3
    weight_decay = 1e-5
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Percentile of validation error to set anomaly threshold; tweak to control sensitivity
    anomaly_percentile = 95.0

# ----------------------
# Dataset
# ----------------------
class VIStackDataset(Dataset):
    def __init__(self, root, use_masks=True, normalize=True):
        self.paths = sorted(glob.glob(os.path.join(root, "*.npy")))
        # Exclude mask files from main list
        self.paths = [p for p in self.paths if not p.endswith("_mask.npy")]
        self.use_masks = use_masks
        self.normalize = normalize
        if len(self.paths) == 0:
            raise FileNotFoundError(f"No .npy stacks found in {root}. Expected arrays shaped (T, C, H, W)")

    def __len__(self):
        return len(self.paths)

    def _norm(self, x: np.ndarray) -> np.ndarray:
        # Robust per‑stack normalization to [-1,1] using percentiles to reduce outlier impact
        # x: (T, C, H, W)
        lo = np.nanpercentile(x, 2)
        hi = np.nanpercentile(x, 98)
        x = np.clip((x - lo) / max(1e-6, (hi - lo)), 0, 1)
        x = x * 2 - 1
        return x.astype(np.float32)

    def __getitem__(self, idx):
        path = self.paths[idx]
        x = np.load(path).astype(np.float32)  # (T, C, H, W)
        if np.isnan(x).any():
            x = np.nan_to_num(x, nan=0.0)
        if self.normalize:
            x = self._norm(x)
        if CFG.use_masks:
            mask_path = path.replace('.npy', '_mask.npy')
            if os.path.exists(mask_path):
                m = np.load(mask_path).astype(np.float32)  # (T, 1, H, W)
            else:
                # default valid mask
                m = np.ones((x.shape[0], 1, x.shape[2], x.shape[3]), dtype=np.float32)
        else:
            m = np.ones((x.shape[0], 1, x.shape[2], x.shape[3]), dtype=np.float32)

        # convert to torch and reorder to (B, C, T, H, W) later
        x = torch.from_numpy(x).permute(1, 0, 2, 3)  # (C, T, H, W)
        m = torch.from_numpy(m).permute(1, 0, 2, 3)  # (1, T, H, W)
        return x, m, os.path.basename(path)

# ----------------------
# Model: 3D Conv Autoencoder
# Input  : (B, C, T, H, W)
# Output : reconstruction with same shape
# ----------------------
class Conv3dAE(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        # Encoder
        self.enc = nn.Sequential(
            nn.Conv3d(in_ch, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=3, padding=1, stride=(2,2,2)),  # downsample T,H,W /2
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.Conv3d(128, 128, kernel_size=3, padding=1, stride=(2,2,2)),
            nn.BatchNorm3d(128), nn.ReLU(inplace=True),
        )
        # Decoder
        self.dec = nn.Sequential(
            nn.ConvTranspose3d(128, 128, kernel_size=4, stride=(2,2,2), padding=1),
            nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.Conv3d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=(2,2,2), padding=1),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, in_ch, kernel_size=3, padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        y = self.dec(z)
        return y

# ----------------------
# Loss with mask (ignores invalid/cloud pixels)
# ----------------------
class MaskedMSE(nn.Module):
    def forward(self, pred, target, mask):
        # pred,target: (B,C,T,H,W), mask: (B,1,T,H,W) in {0,1}
        diff = (pred - target) ** 2
        mask = mask.expand_as(pred)
        diff = diff * mask
        denom = mask.sum().clamp_min(1.0)
        return diff.sum() / denom

# ----------------------
# Utilities
# ----------------------
@torch.no_grad()
def compute_stack_error(model, batch, criterion):
    x, m, _ = batch
    x = x.to(CFG.device)
    m = m.to(CFG.device)
    # add batch dimension and reorder to (B,C,T,H,W)
    if x.dim() == 4:
        x = x.unsqueeze(0)
        m = m.unsqueeze(0)
    x_in = x  # (B,C,T,H,W)
    y = model(x_in)
    loss = criterion(y, x_in, m)
    # per-pixel error map averaged over channels and time
    err_map = ((y - x_in) ** 2 * m.expand_as(y)).mean(dim=1)  # (B,T,H,W)
    err_map = err_map.mean(dim=1)  # (B,H,W)
    return loss.item(), err_map.cpu()

# ----------------------
# Training / Validation
# ----------------------

def train_loop(model, loader, optimizer, criterion):
    model.train()
    running = 0.0
    for x, m, _ in tqdm(loader, desc="train", leave=False):
        x = x.to(CFG.device)  # (B,C,T,H,W) after collate
        m = m.to(CFG.device)
        optimizer.zero_grad()
        y = model(x)
        loss = criterion(y, x, m)
        loss.backward()
        optimizer.step()
        running += loss.item() * x.size(0)
    return running / len(loader.dataset)

@torch.no_grad()
def val_loop(model, loader, criterion):
    model.eval()
    running = 0.0
    all_errors = []
    for x, m, _ in tqdm(loader, desc="val", leave=False):
        x = x.to(CFG.device)
        m = m.to(CFG.device)
        y = model(x)
        loss = criterion(y, x, m)
        running += loss.item() * x.size(0)
        # collect mean reconstruction error per sample (for thresholding)
        per_sample = ((y - x) ** 2 * m.expand_as(y)).flatten(start_dim=1).mean(dim=1)
        all_errors.append(per_sample.detach().cpu())
    all_errors = torch.cat(all_errors)  # (N,)
    return running / len(loader.dataset), all_errors

# custom collate: stack variable sized tensors (assumes identical shapes across a batch)
def collate_fn(batch):
    xs, ms, names = zip(*batch)
    x = torch.stack(xs, dim=0)  # (B,C,T,H,W)
    m = torch.stack(ms, dim=0)  # (B,1,T,H,W)
    return x, m, names

# ----------------------
# Main
# ----------------------
if __name__ == "__main__":
    print(f"Using device: {CFG.device}")

    # Build datasets
    train_ds = VIStackDataset(CFG.train_dir, use_masks=CFG.use_masks)
    val_ds   = VIStackDataset(CFG.val_dir,   use_masks=CFG.use_masks)

    # Infer channels from first sample
    sample_x, _, _ = train_ds[0]
    in_ch = sample_x.shape[0]  # C

    train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds, batch_size=CFG.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # Model, loss, optimizer
    model = Conv3dAE(in_ch=in_ch).to(CFG.device)
    criterion = MaskedMSE()
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)

    best_val = math.inf
    best_path = "best_ae.pt"

    for epoch in range(1, CFG.epochs + 1):
        tr = train_loop(model, train_loader, optimizer, criterion)
        va, val_errors = val_loop(model, val_loader, criterion)
        print(f"Epoch {epoch:03d} | train {tr:.5f} | val {va:.5f}")
        if va < best_val:
            best_val = va
            torch.save({
                'model_state_dict': model.state_dict(),
                'in_ch': in_ch
            }, best_path)

    # Determine anomaly threshold from validation errors
    threshold = np.percentile(val_errors.numpy(), CFG.anomaly_percentile)
    print(f"Anomaly threshold (percentile {CFG.anomaly_percentile}): {threshold:.6f}")

    # Example: run on validation set and save anomaly maps
    os.makedirs("outputs", exist_ok=True)
    model.eval()
    with torch.no_grad():
        for x, m, names in val_loader:
            x = x.to(CFG.device)
            m = m.to(CFG.device)
            y = model(x)
            # per‑pixel mean error over channels/time
            err_map = ((y - x) ** 2 * m.expand_as(y)).mean(dim=1).mean(dim=1)  # (B,H,W)
            err_map = err_map.cpu().numpy()
            for emap, name in zip(err_map, names):
                # Save heatmap as .npy; you can later colorize or export as GeoTIFF
                out_path = os.path.join("outputs", name.replace('.npy', '_anom.npy'))
                np.save(out_path, emap.astype(np.float32))

    print("Done. Saved best model to", best_path)
    print("Per‑tile anomaly maps saved to outputs/*.npy")

