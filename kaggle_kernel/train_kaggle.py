"""
WeldGuard-AI: Camera-Conditioned Spatiotemporal ConvLSTM Training on Kaggle GPU
Trained from scratch on multi-method welding data:
  - Camera Position Conditioning:
      * camera_mode = 0: FIXED camera (stationary cell camera)
      * camera_mode = 1: MOVING_WITH_TORCH (torch-mounted camera)
  - 3-Class Learned State Head + Next-Frame Predictor:
      * 0 = standby_or_flash (non-weld / flashing environment -> NO DEFECT)
      * 1 = nominal_weld (active nominal welding -> NO DEFECT)
      * 2 = welding_defect (burn-through / blowout / turbulence -> DEFECT)
  - Flashing-Environment Robustness Augmentations:
      * Random global exposure/arc-flash pulses on standby & nominal sequences
        so the NN learns to reject flashing environments without hardcoded rules.
"""

import os
import sys
import time
import json
import glob
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------
# 1. Camera-Conditioned Spatiotemporal ConvLSTM Architecture
# ---------------------------------------------------------------------
class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(self, x, h_prev, c_prev):
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(gates, self.hidden_channels, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, height, width, device):
        return (
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
        )


class ConvLSTM(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.cell = ConvLSTMCell(in_channels, hidden_channels, kernel_size)

    def forward(self, x_seq, hidden_state=None):
        batch_size, seq_len, _, height, width = x_seq.size()
        device = x_seq.device
        if hidden_state is None:
            h, c = self.cell.init_hidden(batch_size, height, width, device)
        else:
            h, c = hidden_state

        outputs = []
        for t in range(seq_len):
            h, c = self.cell(x_seq[:, t], h, c)
            outputs.append(h.unsqueeze(1))
        return torch.cat(outputs, dim=1), (h, c)


class SpatiotemporalConvLSTMAutoencoder(nn.Module):
    STATE_LABELS = ("standby_or_flash", "nominal_weld", "welding_defect")

    def __init__(self, in_channels=3, latent_dim=64, num_camera_modes=2, num_states=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_camera_modes = num_camera_modes
        self.num_states = num_states

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.camera_emb = nn.Embedding(num_camera_modes, 16)
        self.film_gamma = nn.Linear(16, latent_dim)
        self.film_beta = nn.Linear(16, latent_dim)

        self.conv_lstm = ConvLSTM(in_channels=latent_dim, hidden_channels=latent_dim, kernel_size=3)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(32, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

        self.state_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + 16, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_states),
        )

    def _encode_sequence(self, x_seq, camera_mode=None):
        batch_size, seq_len, c, h, w = x_seq.size()
        device = x_seq.device
        if camera_mode is None:
            camera_mode = torch.zeros(batch_size, dtype=torch.long, device=device)
        elif isinstance(camera_mode, int):
            camera_mode = torch.full((batch_size,), camera_mode, dtype=torch.long, device=device)

        cam_vec = self.camera_emb(camera_mode)
        gamma = (1.0 + self.film_gamma(cam_vec)).view(batch_size, 1, self.latent_dim, 1, 1)
        beta = self.film_beta(cam_vec).view(batch_size, 1, self.latent_dim, 1, 1)

        x_reshaped = x_seq.view(batch_size * seq_len, c, h, w)
        encoded_feats = self.encoder(x_reshaped)
        _, feat_c, feat_h, feat_w = encoded_feats.size()
        feat_seq = encoded_feats.view(batch_size, seq_len, feat_c, feat_h, feat_w)
        feat_seq = feat_seq * gamma + beta

        _, (h_last, _) = self.conv_lstm(feat_seq)
        return h_last, cam_vec

    def forward(self, x_seq, camera_mode=None):
        h_last, _ = self._encode_sequence(x_seq, camera_mode=camera_mode)
        return self.decoder(h_last)

    def forward_full(self, x_seq, camera_mode=None):
        h_last, cam_vec = self._encode_sequence(x_seq, camera_mode=camera_mode)
        next_frame_pred = self.decoder(h_last)
        avg_pool = torch.mean(h_last, dim=(2, 3))
        max_pool = torch.amax(h_last, dim=(2, 3))
        pooled = torch.cat([avg_pool, max_pool, cam_vec], dim=1)
        state_logits = self.state_head(pooled)
        return next_frame_pred, state_logits


# ---------------------------------------------------------------------
# 2. Camera-Conditioned Welding Dataset with Flashing Robustness
# ---------------------------------------------------------------------
class CameraConditionedWeldingDataset(Dataset):
    def __init__(self, npz_paths, seq_len=8, stride=2, augment=True):
        self.seq_len = seq_len
        self.augment = augment
        self.samples = []  # (frames, start_idx, anchor_frame, camera_mode, state_label, synth_defect_flag)

        for p in npz_paths:
            path = Path(p)
            if not path.exists():
                continue
            data = np.load(path)
            frames = data["frames"]
            num_frames = len(frames)
            window = seq_len + 1
            if num_frames <= window:
                continue

            anchor = data["anchor"].astype(np.float32) if "anchor" in data else np.median(frames[:min(10, num_frames)], axis=0).astype(np.float32)
            cam_mode = int(data["camera_mode"]) if "camera_mode" in data else (0 if "panasonic" in path.name or "xiris" in path.name else 1)
            labels = data["state_labels"] if "state_labels" in data else np.ones(num_frames, dtype=np.int8)

            for s in range(0, num_frames - window, stride):
                lbl = int(labels[s + seq_len])
                self.samples.append((frames, s, anchor, cam_mode, lbl, False))

                # Oversample real defect windows (lbl == 2) so classifier sees balanced defects
                if lbl == 2:
                    for _ in range(8):
                        self.samples.append((frames, s, anchor, cam_mode, lbl, False))

                # Add physically-grounded synthetic localized blowout samples from nominal weld windows
                # ONLY during training augmentation to teach localized dilation vs global flash
                if augment and lbl == 1 and (s % 14 == 0):
                    self.samples.append((frames, s, anchor, cam_mode, 2, True))

        counts = {0: 0, 1: 0, 2: 0}
        for item in self.samples:
            counts[item[4]] = counts.get(item[4], 0) + 1
        print(f"[Dataset] Indexed {len(self.samples)} samples across {len(npz_paths)} archives | States={counts}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frames, start_idx, anchor, cam_mode, state_lbl, synth_defect = self.samples[idx]
        window = frames[start_idx : start_idx + self.seq_len + 1].astype(np.float32).copy()  # [T+1, H, W, 3]

        if self.augment:
            # Global flashing environment augmentation on standby & nominal (teaches NN to ignore ambient flashes!)
            if state_lbl in (0, 1) and np.random.rand() < 0.35:
                flash_t = np.random.randint(0, self.seq_len + 1)
                flash_amp = np.random.uniform(35.0, 95.0)
                window[flash_t] = np.clip(window[flash_t] + flash_amp, 0.0, 255.0)

            # Random horizontal flip preserves weld physics
            if np.random.rand() < 0.5:
                window = window[:, :, ::-1, :].copy()
                anchor = anchor[:, ::-1, :].copy()

            # Synthetic localized pool blowout / turbulence perturbation (for lbl=2 augmentation)
            if synth_defect:
                h, w = window.shape[1], window.shape[2]
                cy, cx = h // 2 + np.random.randint(-12, 13), w // 2 + np.random.randint(-12, 13)
                yy, xx = np.ogrid[:h, :w]
                for t in range(self.seq_len // 2, self.seq_len + 1):
                    r = 18 + (t - self.seq_len // 2) * 5
                    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r ** 2)
                    window[t][mask] = np.clip(window[t][mask] + np.random.uniform(90.0, 160.0), 0.0, 255.0)

        # Compute T0-anchor-subtracted differential representation [0, 1]
        diff_window = np.abs(window - anchor) / 255.0
        t = torch.from_numpy(diff_window).permute(0, 3, 1, 2).float()
        past_seq = t[:self.seq_len]
        target_next = t[self.seq_len]
        return past_seq, target_next, torch.tensor(cam_mode, dtype=torch.long), torch.tensor(state_lbl, dtype=torch.long)


# ---------------------------------------------------------------------
# 3. Main Training & Evaluation Loop
# ---------------------------------------------------------------------
def find_data_paths():
    paths = []
    if os.path.exists("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            for f in files:
                if f.endswith(".npz"):
                    paths.append(os.path.join(root, f))
    if paths:
        return sorted(paths)

    v4_paths = glob.glob("kaggle_dataset_v4/*.npz")
    if v4_paths:
        return sorted(v4_paths)
    return sorted(glob.glob("kaggle_dataset_compact/*.npz"))


def run_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("WeldGuard-AI v4: Camera-Conditioned Spatiotemporal ConvLSTM Training")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    npz_paths = find_data_paths()
    print(f"Discovered archives ({len(npz_paths)}): {npz_paths}")
    if not npz_paths:
        raise FileNotFoundError("No .npz archives found!")

    output_dir = Path("/kaggle/working") if os.path.exists("/kaggle") else Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_len = 8
    stride = 2
    batch_size = 24 if torch.cuda.is_available() else 8
    num_epochs = 16
    learning_rate = 1.2e-3

    # Build train/val split cleanly
    base_ds = CameraConditionedWeldingDataset(npz_paths, seq_len=seq_len, stride=stride, augment=True)
    total_len = len(base_ds)
    train_len = int(0.85 * total_len)
    val_len = total_len - train_len
    train_set, val_set = torch.utils.data.random_split(
        base_ds, [train_len, val_len], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2 if torch.cuda.is_available() else 0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2 if torch.cuda.is_available() else 0)

    model = SpatiotemporalConvLSTMAutoencoder(in_channels=3, latent_dim=64, num_camera_modes=2, num_states=3).to(device)
    mse_criterion = nn.MSELoss()
    ce_criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_score = float("-inf")
    best_model_path = output_dir / "convlstm_weldguard_v4_kaggle.pth"

    start_time = time.time()
    best_val_mse = 0.0
    best_val_acc = 0.0
    nominal_mse_stats = (0.01, 0.005)

    for epoch in range(1, num_epochs + 1):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for past_seq, target_next, cam_mode, state_lbl in train_loader:
            past_seq = past_seq.to(device, non_blocking=True)
            target_next = target_next.to(device, non_blocking=True)
            cam_mode = cam_mode.to(device, non_blocking=True)
            state_lbl = state_lbl.to(device, non_blocking=True)

            optimizer.zero_grad()
            pred_next, state_logits = model.forward_full(past_seq, camera_mode=cam_mode)

            # Reconstruct next frame primarily for nominal/standby sequences
            loss_mse = mse_criterion(pred_next, target_next)
            loss_ce = ce_criterion(state_logits, state_lbl)
            loss = loss_mse + 0.15 * loss_ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss += loss.item() * len(past_seq)
            n_tr += len(past_seq)

        scheduler.step()
        avg_tr_loss = tr_loss / max(1, n_tr)

        # Validation
        model.eval()
        val_loss = 0.0
        val_mse_sum = 0.0
        n_val = 0
        correct = 0
        nom_mses = []
        with torch.no_grad():
            for past_seq, target_next, cam_mode, state_lbl in val_loader:
                past_seq = past_seq.to(device, non_blocking=True)
                target_next = target_next.to(device, non_blocking=True)
                cam_mode = cam_mode.to(device, non_blocking=True)
                state_lbl = state_lbl.to(device, non_blocking=True)

                pred_next, state_logits = model.forward_full(past_seq, camera_mode=cam_mode)
                per_sample_mse = torch.mean((pred_next - target_next) ** 2, dim=(1, 2, 3))
                for m_val, s_lbl in zip(per_sample_mse.cpu().numpy(), state_lbl.cpu().numpy()):
                    if s_lbl in (0, 1):
                        nom_mses.append(float(m_val))

                loss_mse = mse_criterion(pred_next, target_next)
                loss_ce = ce_criterion(state_logits, state_lbl)
                loss = loss_mse + 0.15 * loss_ce

                val_loss += loss.item() * len(past_seq)
                val_mse_sum += loss_mse.item() * len(past_seq)
                preds = torch.argmax(state_logits, dim=-1)
                correct += (preds == state_lbl).sum().item()
                n_val += len(past_seq)

        avg_val_loss = val_loss / max(1, n_val)
        avg_val_mse = val_mse_sum / max(1, n_val)
        val_acc = 100.0 * correct / max(1, n_val)
        history["train_loss"].append(avg_tr_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)

        # Composite selection score: high classification accuracy + low MSE
        score = val_acc - 500.0 * avg_val_mse
        elapsed = time.time() - start_time
        print(f"Epoch [{epoch:02d}/{num_epochs:02d}] | Train Loss: {avg_tr_loss:.5f} | Val MSE: {avg_val_mse:.5f} | Val State Acc: {val_acc:.2f}% | {elapsed:.1f}s")

        if score > best_score:
            best_score = score
            best_val_mse = avg_val_mse
            best_val_acc = val_acc
            if nom_mses:
                nominal_mse_stats = (float(np.mean(nom_mses)), float(np.std(nom_mses)))
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_mse": best_val_mse,
                "val_acc": best_val_acc,
                "nominal_mse_mean": nominal_mse_stats[0],
                "nominal_mse_std": nominal_mse_stats[1],
                "seq_len": seq_len,
                "latent_dim": 64,
                "camera_conditioned": True,
                "state_labels": list(SpatiotemporalConvLSTMAutoencoder.STATE_LABELS),
            }, best_model_path)
            print(f"  --> Saved best checkpoint: {best_model_path.name} (Acc={best_val_acc:.2f}%, MSE={best_val_mse:.5f})")

    # Save training curves & report
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(range(1, num_epochs + 1), history["train_loss"], label="Train Loss", color="#00f0ff", linewidth=2)
    ax1.plot(range(1, num_epochs + 1), history["val_loss"], label="Val Loss", color="#ef4444", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Combined Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")
    ax2 = ax1.twinx()
    ax2.plot(range(1, num_epochs + 1), history["val_acc"], label="Val State Acc (%)", color="#10b981", linestyle="--", linewidth=2)
    ax2.set_ylabel("State Classification Acc (%)")
    ax2.legend(loc="upper right")
    plt.title("WeldGuard-AI v4: Camera-Conditioned ConvLSTM Training (Kaggle GPU)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss_curve_v4.png", dpi=150)
    plt.close()

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "num_epochs": num_epochs,
        "best_val_mse": round(float(best_val_mse), 6),
        "best_val_acc_pct": round(float(best_val_acc), 2),
        "nominal_mse_mean": round(nominal_mse_stats[0], 6),
        "nominal_mse_std": round(nominal_mse_stats[1], 6),
        "total_training_time_sec": round(time.time() - start_time, 2),
    }
    with open(output_dir / "training_report_v4.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nTraining Complete!", json.dumps(report, indent=2))

    # -----------------------------------------------------------------
    # 4. Full Video-Level Inference Evaluation on Kaggle GPU (No Hardcoded Rules)
    # -----------------------------------------------------------------
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    mse_thresh = nominal_mse_stats[0] + 3.2 * max(0.003, nominal_mse_stats[1])

    eval_results = []
    fig_ev, axes_ev = plt.subplots(2, 2, figsize=(13, 8))
    axes_flat = axes_ev.flatten()
    plot_idx = 0

    for p in npz_paths:
        path = Path(p)
        data = np.load(path)
        frames = data["frames"]
        num_frames = len(frames)
        if num_frames <= seq_len + 1:
            continue
        anchor = data["anchor"].astype(np.float32) if "anchor" in data else np.median(frames[:min(10, num_frames)], axis=0).astype(np.float32)
        cam_mode = int(data["camera_mode"]) if "camera_mode" in data else (0 if "panasonic" in path.name or "xiris" in path.name else 1)
        labels = data["state_labels"] if "state_labels" in data else np.ones(num_frames, dtype=np.int8)

        # Evaluate sliding windows across the entire video (no standby/arc hardcoding!)
        p_defects = []
        p_standbys = []
        mses = []
        gt_labels = []
        with torch.no_grad():
            for s in range(0, num_frames - seq_len - 1, 2):
                win = frames[s : s + seq_len + 1].astype(np.float32)
                diff_win = np.abs(win - anchor) / 255.0
                t = torch.from_numpy(diff_win).permute(0, 3, 1, 2).float().to(device)
                past = t[:seq_len].unsqueeze(0)
                nxt = t[seq_len].unsqueeze(0)
                cam_t = torch.tensor([cam_mode], dtype=torch.long, device=device)
                pred_next, logits = model.forward_full(past, camera_mode=cam_t)
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                mse_val = float(torch.mean((pred_next - nxt) ** 2).item())

                p_standbys.append(float(probs[0]))
                p_defects.append(float(probs[2]))
                mses.append(mse_val)
                gt_labels.append(int(labels[s + seq_len]))

        p_def_arr = np.array(p_defects)
        gt_arr = np.array(gt_labels)
        pred_defect_flags = (p_def_arr >= 0.65)
        nom_mask = (gt_arr != 2)
        def_mask = (gt_arr == 2)
        fpr = float(np.mean(pred_defect_flags[nom_mask])) * 100.0 if np.any(nom_mask) else 0.0
        tpr = float(np.mean(pred_defect_flags[def_mask])) * 100.0 if np.any(def_mask) else None

        vid_res = {
            "archive": path.name,
            "camera_mode": "fixed" if cam_mode == 0 else "moving_with_torch",
            "windows_evaluated": len(p_defects),
            "false_positive_rate_pct": round(fpr, 2),
            "defect_recall_pct": round(tpr, 2) if tpr is not None else None,
            "max_defect_prob": round(float(np.max(p_def_arr)), 4),
            "mean_mse": round(float(np.mean(mses)), 6),
        }
        eval_results.append(vid_res)
        print(f"[Eval] {path.name} (cam={vid_res['camera_mode']}): FPR={vid_res['false_positive_rate_pct']}%, DefectRecall={vid_res['defect_recall_pct']}, MaxP_def={vid_res['max_defect_prob']}")

        if plot_idx < 4:
            ax = axes_flat[plot_idx]
            ax.plot(p_def_arr, color="#ef4444", label="P(defect)", linewidth=1.5)
            ax.plot(p_standbys, color="#3b82f6", alpha=0.6, label="P(standby/flash)", linewidth=1.0)
            ax.axhline(0.65, color="#f59e0b", linestyle="--", linewidth=1.0, label="Threshold")
            ax.set_title(f"{path.name} (cam={vid_res['camera_mode']})", fontsize=10)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            plot_idx += 1

    plt.tight_layout()
    plt.savefig(output_dir / "eval_curves_v4.png", dpi=150)
    plt.close()

    with open(output_dir / "eval_report_v4.json", "w", encoding="utf-8") as f:
        json.dump({"mse_threshold": round(mse_thresh, 6), "videos": eval_results}, f, indent=2)
    print(f"[Eval] Saved Kaggle GPU evaluation report & curves to {output_dir}")


if __name__ == "__main__":
    run_training()
