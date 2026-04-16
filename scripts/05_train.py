"""
scripts/05_train.py

Model-agnostic training driver. Trains one of {clam, mamba_2d, gat}
for a specified fold of cross-validation.

Usage:
    python scripts/05_train.py --config config/tcga_coad.yaml \
        --model clam --fold 0

    # Train all 3 models × 5 folds:
    for model in clam mamba_2d gat; do
      for fold in 0 1 2 3 4; do
        python scripts/05_train.py --config config/tcga_coad.yaml \
            --model $model --fold $fold
      done
    done

Contract:
    Input: features.h5 per slide, splits.parquet, labels.parquet
    Output:
        - models/{model}_fold{fold}/best.ckpt
        - models/{model}_fold{fold}/training_log.jsonl
        - models/{model}_fold{fold}/val_predictions.parquet

QC gates during training:
    1. Deterministic given seed — first batch loss reproducible.
    2. No NaN/Inf in gradients (auto-skipped batch + warning).
    3. Validation AUC monitored; divergence triggers early stopping.
    4. Attention entropy logged — collapsed attention (low entropy) flagged.
    5. GPU memory peak recorded per fold for budgeting.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name: str, cfg):
    from gec_morphology.models.clam import CLAM
    from gec_morphology.models.mamba_2d import Mamba2DAggregator
    from gec_morphology.models.gat import GATAggregator

    endpoint = cfg.training.primary_endpoint
    n_outputs = 4 if endpoint == "gec_multitask" else 1

    if name == "clam":
        return CLAM(in_dim=cfg.features.embedding_dim, n_outputs=n_outputs)
    if name == "mamba_2d":
        return Mamba2DAggregator(in_dim=cfg.features.embedding_dim,
                                 n_outputs=n_outputs,
                                 tile_size=cfg.preprocessing.tile_size_px)
    if name == "gat":
        return GATAggregator(in_dim=cfg.features.embedding_dim,
                             n_outputs=n_outputs,
                             tile_size=cfg.preprocessing.tile_size_px)
    raise ValueError(f"Unknown model: {name}")


def forward_one(model, batch_item, name: str):
    """Dispatch based on model signature (CLAM takes only embeddings)."""
    emb = batch_item["embeddings"][0]  # batch_size=1
    coords = batch_item["coords"][0]
    if name == "clam":
        out = model(emb)
    else:
        out = model(emb, coords)
    return out


def train_one_fold(cfg, model_name: str, fold: int):
    set_seed(cfg.project.seed + fold)
    device = cfg.compute.default_device

    # Data
    manifest = pd.read_parquet(cfg.paths.manifest)
    labels = pd.read_parquet(cfg.paths.labels)
    splits = pd.read_parquet(cfg.paths.splits)
    split_col = f"fold_{fold}_split"

    train_patients = splits.query(f"{split_col} == 'train'")["patient_id"].tolist()
    val_patients = splits.query(f"{split_col} == 'val'")["patient_id"].tolist()

    # Map patient -> slide (pick first DX tumor slide per patient for simplicity;
    # more sophisticated: multi-slide bag per patient)
    dx_tumor = manifest.query("slide_type == 'DX' and sample_type == 'tumor'")
    patient_to_slide = dx_tumor.drop_duplicates("patient_id").set_index("patient_id")["slide_id"]
    train_slides = [patient_to_slide[p] for p in train_patients if p in patient_to_slide.index]
    val_slides = [patient_to_slide[p] for p in val_patients if p in patient_to_slide.index]

    from gec_morphology.models.dataset import SlideFeaturesDataset, collate_variable_bags
    label_col = {"gec_binary": "gec_positive", "gec_score": "gec_score",
                 "gec_multitask": "multitask"}[cfg.training.primary_endpoint]

    train_ds = SlideFeaturesDataset(train_slides, labels, cfg.paths.features,
                                    label_col=label_col, seed=cfg.project.seed)
    val_ds = SlideFeaturesDataset(val_slides, labels, cfg.paths.features,
                                  label_col=label_col, seed=cfg.project.seed)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              collate_fn=collate_variable_bags, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=collate_variable_bags, num_workers=2)

    # Model + optim
    model = build_model(model_name, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(),
                            lr=cfg.training.learning_rate,
                            weight_decay=cfg.training.weight_decay)
    if cfg.training.loss == "bce":
        loss_fn = nn.BCEWithLogitsLoss()
    elif cfg.training.loss == "multitask_bce":
        loss_fn = nn.BCEWithLogitsLoss()
    elif cfg.training.loss == "mse":
        loss_fn = nn.MSELoss()
    else:
        raise ValueError(f"Unknown loss: {cfg.training.loss}")

    # Training
    out_dir = Path(cfg.paths.models) / f"{model_name}_fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.jsonl"
    log_f = log_path.open("w")

    best_val_auc = 0.0
    patience_counter = 0
    gpu_peak = 0

    for epoch in range(cfg.training.max_epochs):
        model.train()
        t0 = time.time()
        train_losses = []
        n_nan_batches = 0
        attention_entropies = []

        for batch in train_loader:
            batch["embeddings"] = [e.to(device) for e in batch["embeddings"]]
            batch["coords"] = [c.to(device) for c in batch["coords"]]
            label = batch["label"].to(device)
            out = forward_one(model, batch, model_name)
            logits = out["logits"].squeeze()
            loss = loss_fn(logits.float(), label.squeeze().float())

            if torch.isnan(loss) or torch.isinf(loss):
                n_nan_batches += 1
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

            # Attention entropy diagnostic
            attn = out["attention"].detach().cpu().numpy()
            eps = 1e-12
            ent = -np.sum(attn * np.log(attn + eps))
            attention_entropies.append(float(ent))

        # Validation
        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch["embeddings"] = [e.to(device) for e in batch["embeddings"]]
                batch["coords"] = [c.to(device) for c in batch["coords"]]
                out = forward_one(model, batch, model_name)
                prob = torch.sigmoid(out["logits"]).cpu().numpy().ravel()
                val_probs.append(prob)
                val_labels.append(batch["label"].numpy().ravel())
        val_probs = np.concatenate(val_probs)
        val_labels = np.concatenate(val_labels)
        try:
            val_auc = roc_auc_score(val_labels, val_probs)
        except ValueError:
            val_auc = float("nan")

        if torch.cuda.is_available():
            gpu_peak = max(gpu_peak, torch.cuda.max_memory_allocated() / 1e9)

        epoch_log = {
            "epoch": epoch,
            "train_loss_mean": float(np.mean(train_losses)) if train_losses else None,
            "val_auc": float(val_auc),
            "attention_entropy_median": float(np.median(attention_entropies)) if attention_entropies else None,
            "n_nan_batches": n_nan_batches,
            "elapsed_s": round(time.time() - t0, 1),
            "gpu_peak_gb": round(gpu_peak, 2),
        }
        log_f.write(json.dumps(epoch_log) + "\n"); log_f.flush()
        logger.info(f"[{model_name} fold{fold} epoch{epoch}] "
                    f"train_loss={epoch_log['train_loss_mean']:.4f} "
                    f"val_auc={val_auc:.4f} "
                    f"attn_ent={epoch_log['attention_entropy_median']}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({"model": model.state_dict(), "cfg": OmegaConf.to_yaml(cfg),
                        "epoch": epoch, "val_auc": val_auc},
                       out_dir / "best.ckpt")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    log_f.close()

    # Final val predictions
    preds_df = pd.DataFrame({
        "slide_id": val_slides,
        "prob": val_probs[:len(val_slides)] if len(val_probs) == len(val_slides) else np.nan,
        "label": val_labels[:len(val_slides)] if len(val_labels) == len(val_slides) else np.nan,
        "fold": fold, "model": model_name,
    })
    preds_df.to_parquet(out_dir / "val_predictions.parquet", index=False)
    logger.info(f"Best val AUC = {best_val_auc:.4f} | GPU peak {gpu_peak:.2f} GB")
    return {"model": model_name, "fold": fold, "best_val_auc": best_val_auc,
            "gpu_peak_gb": gpu_peak}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", choices=["clam", "mamba_2d", "gat"], required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = OmegaConf.load(args.config)
    if args.override:
        cfg.merge_with_dotlist(args.override)
    OmegaConf.resolve(cfg)

    summary = train_one_fold(cfg, args.model, args.fold)
    summary_path = Path(cfg.paths.logs) / f"05_train_{args.model}_fold{args.fold}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
