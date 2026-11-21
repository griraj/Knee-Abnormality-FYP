# %% [markdown]
# ## 5. Train frozen ResNet18 on the existing three folds
# Run after the M3 setup, label audit, cache verification, model definition and
# smoke-check cells. Four epochs are fixed before examining held-out metrics.
# Frozen ImageNet features are computed once without labels or fitted transforms.
# Each fold receives a new head, optimizer and training-only class weights.
# The held-out fold is evaluated only after the fixed training budget.

# %%
import copy
import time
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

TRAIN_OUTPUT = OUTPUT / "resnet18_3fold"
TRAIN_OUTPUT.mkdir(exist_ok=True)
EPOCHS = 4
BATCH_SIZE = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5

if images.shape != (len(manifest), 3, 8, 224, 224):
    raise ValueError("Run the cache verification cell before training")
if not np.array_equal(y, manifest[TARGETS].to_numpy(dtype=np.float32)):
    raise ValueError("Labels no longer align with the verified manifest")
fold_assignment = manifest["fold"].to_numpy()
if set(fold_assignment.tolist()) != {0, 1, 2}:
    raise ValueError("Expected three verified study folds")

# Start from the exact initialized weights, irrespective of interactive changes.
initial = torch.load(OUTPUT / "resnet18_INITIALIZED_NOT_TRAINED.pt",
                     map_location="cpu", weights_only=False)
model = MultiPlaneResNet18(num_labels=len(TARGETS)).to(DEVICE)
model.load_state_dict(initial["state_dict"])
model.eval()
if any(p.requires_grad for p in model.encoder.parameters()):
    raise ValueError("This experiment requires a frozen encoder")
start = time.perf_counter()
features = []
with torch.no_grad():
    for study_index in range(len(images)):
        flat = torch.from_numpy(images[study_index]).reshape(-1, 1, 224, 224).to(DEVICE)
        parts = []
        for part in flat.split(model.chunk_size):
            rgb = part.float().div(255).repeat(1, 3, 1, 1)
            parts.append(model.encoder((rgb - model.mean) / model.std))
        pooled = torch.cat(parts).reshape(3, 8, 512).mean(dim=1).reshape(-1)
        features.append(pooled.cpu())
        if (study_index + 1) % 10 == 0 or study_index + 1 == len(images):
            print(f"Frozen feature extraction: {study_index + 1}/{len(images)}", flush=True)
features = torch.stack(features)
feature_seconds = time.perf_counter() - start
if features.shape != (len(images), 1536) or not torch.isfinite(features).all():
    raise ValueError("Invalid frozen features")
with torch.no_grad():
    direct = model(torch.from_numpy(images[:1]).to(DEVICE))
    cached = model.head(features[:1].to(DEVICE))
assert torch.allclose(direct, cached, atol=1e-5, rtol=1e-4), "Feature path differs from full model"
# Includes internal study association; keep this artifact private.
np.savez_compressed(TRAIN_OUTPUT / "frozen_features_PRIVATE.npz",
                    features=features.numpy(),
                    study_ids=manifest["StudyInstanceUID"].astype(str).to_numpy(dtype=str),
                    targets=np.asarray(TARGETS), planes=np.asarray(PLANES))

# %% [markdown]
# ## 6. Fixed-fold training and held-out predictions
# AUROC and average precision are computed per target. Sensitivity/specificity
# use the predeclared 0.5 threshold, not a threshold optimized on held-out data.
# These scores are not calibrated diagnostic probabilities.

# %%
oof_resnet = np.full(y.shape, np.nan, dtype=np.float32)
seen = np.zeros(len(y), dtype=np.int8)
epoch_records = []
fold_records = []
head_template = copy.deepcopy(model.head).cpu()
fold_start = time.perf_counter()
for fold in range(3):
    fold_seed = SEED + fold
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    torch.manual_seed(fold_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fold_seed)
    train_indices = np.flatnonzero(fold_assignment != fold)
    val_indices = np.flatnonzero(fold_assignment == fold)
    assert not set(train_indices) & set(val_indices)
    # Reset each layer's classifier parameters for a fresh fold.
    head = copy.deepcopy(head_template).to(DEVICE)
    for module in head.modules():
        if isinstance(module, nn.Linear):
            module.reset_parameters()
    train_targets = torch.from_numpy(y[train_indices])
    pos_weight = training_pos_weight(train_targets).to(DEVICE)
    loader = DataLoader(TensorDataset(features[train_indices], train_targets),
                        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(fold_seed))
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    for epoch in range(1, EPOCHS + 1):
        head.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = masked_bce(head(batch_x.to(DEVICE)), batch_y.to(DEVICE), pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
        epoch_records.append({"fold": fold, "epoch": epoch,
                              "train_loss": total_loss / len(train_indices)})
        print(f"fold {fold} epoch {epoch}/{EPOCHS} train_loss={total_loss / len(train_indices):.4f}", flush=True)
    head.eval()
    with torch.no_grad():
        probabilities = head(features[val_indices].to(DEVICE)).sigmoid().cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Nonfinite held-out predictions")
    oof_resnet[val_indices] = probabilities
    seen[val_indices] += 1
    for i, target in enumerate(TARGETS):
        truth = y[val_indices, i]
        tn, fp, fn, tp = confusion_matrix(truth, probabilities[:, i] >= THRESHOLD,
                                         labels=[0, 1]).ravel()
        fold_records.append({"fold": fold, "target": target,
                             "positive": int(truth.sum()), "negative": int(len(truth) - truth.sum()),
                             "roc_auc": roc_auc_score(truth, probabilities[:, i]),
                             "average_precision": average_precision_score(truth, probabilities[:, i]),
                             "sensitivity_at_0_5": tp / (tp + fn),
                             "specificity_at_0_5": tn / (tn + fp)})
    # Save a complete loadable MRI model per fold, not just its head.
    model.head.load_state_dict(head.state_dict())
    fold_config = {**initial["config"], "stage": "trained_frozen_encoder",
                   "fold": fold, "seed": fold_seed, "epochs": EPOCHS,
                   "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
                   "weight_decay": WEIGHT_DECAY, "threshold": THRESHOLD,
                   "selection": "fixed final epoch; no held-out model selection"}
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": fold_config, "optimizer_state_dict": optimizer.state_dict(),
                "train_indices": train_indices.tolist(), "validation_indices": val_indices.tolist()},
               TRAIN_OUTPUT / f"resnet18_fold_{fold}.pt")
assert (seen == 1).all() and np.isfinite(oof_resnet).all()
fold_df_resnet = pd.DataFrame(fold_records)
fold_df_resnet.to_csv(TRAIN_OUTPUT / "per_fold_metrics.csv", index=False)
pd.DataFrame(epoch_records).to_csv(TRAIN_OUTPUT / "training_history.csv", index=False)
prediction_frame = pd.DataFrame(oof_resnet, columns=TARGETS)
prediction_frame.insert(0, "fold", fold_assignment)
prediction_frame.insert(0, "StudyInstanceUID", manifest["StudyInstanceUID"].to_numpy())
prediction_frame.to_csv(TRAIN_OUTPUT / "oof_predictions_PRIVATE.csv", index=False)
class_records = []
for i, target in enumerate(TARGETS):
    tn, fp, fn, tp = confusion_matrix(y[:, i], oof_resnet[:, i] >= THRESHOLD, labels=[0, 1]).ravel()
    class_records.append({"target": target, "positive": int(y[:, i].sum()),
                          "negative": int(len(y) - y[:, i].sum()),
                          "roc_auc": roc_auc_score(y[:, i], oof_resnet[:, i]),
                          "average_precision": average_precision_score(y[:, i], oof_resnet[:, i]),
                          "sensitivity_at_0_5": tp / (tp + fn),
                          "specificity_at_0_5": tn / (tn + fp)})
class_df_resnet = pd.DataFrame(class_records)
class_df_resnet.to_csv(TRAIN_OUTPUT / "classwise_oof_metrics.csv", index=False)
result_summary = {"experiment": "frozen_pretrained_resnet18_three_plane",
                  "studies": len(y), "fold_sizes": [int((fold_assignment == f).sum()) for f in range(3)],
                  "epochs_per_fold": EPOCHS,
                  "pooled_oof_macro_auc": float(class_df_resnet.roc_auc.mean()),
                  "pooled_oof_macro_ap": float(class_df_resnet.average_precision.mean()),
                  "mean_fold_macro_auc": float(fold_df_resnet.groupby("fold").roc_auc.mean().mean()),
                  "fold_macro_auc_std": float(fold_df_resnet.groupby("fold").roc_auc.mean().std(ddof=1)),
                  "feature_extraction_seconds": feature_seconds,
                  "head_training_evaluation_seconds": time.perf_counter() - fold_start,
                  "interpretation": "Exploratory 58-study OOF evaluation; no independent test or superiority claim.",
                  "comparison_limit": "Original CNN used 96px encoder inputs; ResNet18 uses 224px. Backbone-only effects are not isolated."}
(TRAIN_OUTPUT / "summary.json").write_text(json.dumps(result_summary, indent=2))
print(class_df_resnet.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(json.dumps(result_summary, indent=2))
print("PASS: every study predicted exactly once out of fold; three trained checkpoints saved.")

# %%
# Verify saved checkpoints against held-out MRI predictions.
verification = []
for fold in range(3):
    checkpoint_path = TRAIN_OUTPUT / f"resnet18_fold_{fold}.pt"
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert saved["config"]["fold"] == fold
    check_model = MultiPlaneResNet18(num_labels=len(TARGETS)).to(DEVICE)
    check_model.load_state_dict(saved["state_dict"])
    check_model.eval()
    row = saved["validation_indices"][0]
    assert fold_assignment[row] == fold
    with torch.no_grad():
        restored = check_model(torch.from_numpy(images[row:row+1]).to(DEVICE)).sigmoid().cpu().numpy()[0]
    assert np.allclose(restored, oof_resnet[row], atol=1e-5, rtol=1e-4)
    verification.append({"fold": fold, "checkpoint_bytes": checkpoint_path.stat().st_size,
                         "reload_prediction_matches": True})
    del check_model
(TRAIN_OUTPUT / "checkpoint_verification.json").write_text(json.dumps(verification, indent=2))
print("PASS: all three saved checkpoints reload and reproduce held-out MRI predictions.")
print(json.dumps(verification, indent=2))
