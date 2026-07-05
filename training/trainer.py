"""
training/trainer.py
────────────────────
QC-aware training loop for spine MRI classification / segmentation models.

Key features
────────────
  • WeightedRandomSampler — harder images sampled more frequently.
  • QCLossWrapper         — higher loss weight on C/D grade images.
  • Per-epoch QC grade accuracy breakdown in TensorBoard / CSV.
  • Automatic mixed precision (AMP) support.
  • Checkpoint saving with grade-stratified validation accuracy.
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    _TORCH = True
except ImportError:
    _TORCH = False

from training.dataset import DicomQCDataset, QCLossWrapper

# ─────────────────────────────────────────────────────────────────────────────

def train(
    manifest_csv:   str,
    model:          "nn.Module",
    output_dir:     str,
    grade_sample_w: Dict[str, float],
    grade_loss_w:   Dict[str, float],
    num_epochs:     int  = 50,
    batch_size:     int  = 16,
    lr:             float = 1e-4,
    image_size:     tuple = (256, 256),
    val_split:      float = 0.2,
    device:         str  = "cuda",
    use_amp:        bool = True,
):
    """
    Train a model with QC-aware sampling and loss weighting.

    Parameters
    ----------
    manifest_csv     Path to augmentation_log.csv or custom manifest.
    model            PyTorch model (already initialised).
    output_dir       Where to save checkpoints and training logs.
    grade_sample_w   Sampling weights per grade {"A":1,"B":1.5,"C":3,"D":5}.
    grade_loss_w     Loss weights per grade      {"A":1,"B":1.2,"C":1.5,"D":2}.
    """
    if not _TORCH:
        raise ImportError("PyTorch is required for training. pip install torch")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ── Dataset ───────────────────────────────────────────────────────────────
    full_dataset = DicomQCDataset(
        manifest_csv  = manifest_csv,
        grade_weights = grade_sample_w,
        image_size    = image_size,
    )

    n_val   = int(len(full_dataset) * val_split)
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Subset-safe WeightedSampler
    train_weights = [
        grade_sample_w.get(full_dataset.records[i]["grade"], 1.0)
        for i in train_ds.indices
    ]
    sampler = torch.utils.data.WeightedRandomSampler(
        train_weights, num_samples=len(train_weights), replacement=True
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # ── Model / Optimiser / Loss ───────────────────────────────────────────────
    model = model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=num_epochs
    )

    base_loss = nn.CrossEntropyLoss(reduction="none")
    criterion = QCLossWrapper(base_loss, grade_loss_w)

    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == "cuda" else None

    # ── Training log CSV ──────────────────────────────────────────────────────
    log_path = output_dir / "training_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "train_loss", "val_loss", "val_acc",
            "val_acc_A", "val_acc_B", "val_acc_C", "val_acc_D", "lr", "elapsed_s"
        ])

    best_val_acc = 0.0
    t_start      = time.time()

    for epoch in range(1, num_epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for images, labels, grades in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimiser.zero_grad()

            if scaler:
                with torch.cuda.amp.autocast():
                    logits = model(images)
                    loss   = criterion(logits, labels, grades)
                scaler.scale(loss).backward()
                scaler.step(optimiser)
                scaler.update()
            else:
                logits = model(images)
                loss   = criterion(logits, labels, grades)
                loss.backward()
                optimiser.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss   = 0.0
        grade_correct: Dict[str, int]   = {"A": 0, "B": 0, "C": 0, "D": 0}
        grade_total:   Dict[str, int]   = {"A": 0, "B": 0, "C": 0, "D": 0}
        total_correct  = 0
        total_samples  = 0

        with torch.no_grad():
            for images, labels, grades in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                if scaler:
                    with torch.cuda.amp.autocast():
                        logits = model(images)
                else:
                    logits = model(images)

                loss = nn.CrossEntropyLoss()(logits, labels)
                val_loss += loss.item()

                preds = logits.argmax(dim=1)
                for pred, label, grade in zip(preds, labels, grades):
                    correct = int(pred.item() == label.item())
                    grade_correct[grade] = grade_correct.get(grade, 0) + correct
                    grade_total[grade]   = grade_total.get(grade,   0) + 1
                    total_correct += correct
                    total_samples += 1

        val_loss /= len(val_loader)
        val_acc   = total_correct / max(total_samples, 1)

        grade_accs = {
            g: grade_correct[g] / max(grade_total[g], 1)
            for g in "ABCD"
        }

        elapsed = time.time() - t_start
        lr_now  = scheduler.get_last_lr()[0]

        logger.info(
            "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | "
            "val_acc=%.3f [A:%.2f B:%.2f C:%.2f D:%.2f] | lr=%.6f",
            epoch, num_epochs, train_loss, val_loss, val_acc,
            grade_accs["A"], grade_accs["B"], grade_accs["C"], grade_accs["D"],
            lr_now,
        )

        # ── Log ───────────────────────────────────────────────────────────────
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, round(train_loss, 5), round(val_loss, 5), round(val_acc, 4),
                round(grade_accs["A"], 4), round(grade_accs["B"], 4),
                round(grade_accs["C"], 4), round(grade_accs["D"], 4),
                round(lr_now, 7), round(elapsed, 1),
            ])

        # ── Checkpoint ────────────────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = output_dir / "best_model.pt"
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "val_acc":    val_acc,
                "grade_accs": grade_accs,
            }, ckpt_path)
            logger.info("  ✓ Checkpoint saved (val_acc=%.4f)", val_acc)

    logger.info("Training complete. Best val_acc=%.4f", best_val_acc)
    return best_val_acc


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__" and _TORCH:
    import torchvision.models as tvm

    parser = argparse.ArgumentParser(description="QC-aware DICOM model trainer")
    parser.add_argument("--manifest",   required=True, help="Path to manifest CSV")
    parser.add_argument("--output",     default="./checkpoints")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--device",     default="cuda")
    args = parser.parse_args()

    # Example: ResNet-18 with 1-channel input
    model = tvm.resnet18(pretrained=False)
    model.conv1 = torch.nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )

    grade_sample_weights = {"A": 1.0, "B": 1.5, "C": 3.0, "D": 5.0}
    grade_loss_weights   = {"A": 1.0, "B": 1.2, "C": 1.5, "D": 2.0}

    train(
        manifest_csv   = args.manifest,
        model          = model,
        output_dir     = args.output,
        grade_sample_w = grade_sample_weights,
        grade_loss_w   = grade_loss_weights,
        num_epochs     = args.epochs,
        batch_size     = args.batch_size,
        lr             = args.lr,
        device         = args.device,
    )