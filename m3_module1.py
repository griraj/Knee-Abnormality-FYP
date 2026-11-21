# %% [markdown]
# # Module 1 - M3 label audit and pretrained ResNet18
# Append these cells to Module 1. Existing baseline cells remain unchanged.
# Run the audit first. This stage prepares the model; it does not train it.
# The 58-study result remains exploratory. No automatic report labels are used.

# %%
from pathlib import Path
import hashlib
import json
import platform
import random

import numpy as np
import pandas as pd

TARGETS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]
PLANES = ["Sagittal", "Coronal", "Axial"]
SEED = 42
OUTPUT = Path("/kaggle/working/m3_module1")
OUTPUT.mkdir(parents=True, exist_ok=True)
ROOT = Path("/kaggle/input/competitions/rsna-knee-abnormality-detection")
if not (ROOT / "train.csv").is_file():
    candidates = [p.parent for p in Path("/kaggle/input").rglob("train.csv")
                  if (p.parent / "train_series.csv").is_file()]
    if len(candidates) != 1:
        raise FileNotFoundError("Attach the RSNA competition input; dataset root is ambiguous or absent.")
    ROOT = candidates[0]

# %% [markdown]
# ## 1. Audit label coverage and target scope
# Missing targets remain unknown. A partially labeled study can contribute only
# its observed targets using masked loss. Fully unlabeled studies cannot provide
# supervised classification targets. Report text is neither loaded nor exported.
# The proposal's unsupported targets need new verified annotations or an explicit
# scope revision with the supervisor. No existing column is a substitute for them.

# %%
labels = pd.read_csv(ROOT / "train.csv", usecols=["StudyInstanceUID", *TARGETS],
                     dtype={"StudyInstanceUID": "string"})
if labels["StudyInstanceUID"].isna().any() or labels["StudyInstanceUID"].duplicated().any():
    raise ValueError("Missing or duplicate study identifiers; resolve before training.")
for target in TARGETS:
    values = pd.to_numeric(labels[target], errors="raise")
    if not values.dropna().isin([0, 1]).all():
        raise ValueError(f"Unexpected target encoding: {target}")
    labels[target] = values

observed = labels[TARGETS].notna()
complete = observed.all(axis=1)
any_observed = observed.any(axis=1)
coverage = pd.DataFrame({
    "target": TARGETS,
    "observed": observed.sum().to_numpy(),
    "positive": labels[TARGETS].eq(1).sum().to_numpy(),
    "negative": labels[TARGETS].eq(0).sum().to_numpy(),
    "unknown": labels[TARGETS].isna().sum().to_numpy(),
})
coverage["positive_fraction_observed"] = coverage["positive"] / coverage["observed"].replace(0, np.nan)
coverage["complete_case_positive"] = labels.loc[complete, TARGETS].eq(1).sum().to_numpy()
coverage["complete_case_negative"] = labels.loc[complete, TARGETS].eq(0).sum().to_numpy()
coverage.to_csv(OUTPUT / "label_coverage.csv", index=False)
print(coverage.to_string(index=False))

summary = {
    "studies": len(labels), "complete_labels": int(complete.sum()),
    "partial_labels": int((any_observed & ~complete).sum()),
    "fully_unlabeled": int((~any_observed).sum()),
    "additional_studies_available_with_masked_loss": int((any_observed & ~complete).sum()),
    "label_policy": "Use provided observed binary labels only; missing is unknown.",
    "grouping_limit": "Study grouping is available; patient-level independence is unverified without a patient mapping.",
    "annotation_limit": "Code cannot create new verified ground truth; additional annotations remain a data requirement.",
    "protocol": "Preserve existing expert cohort and folds for the first baseline comparison.",
}
(OUTPUT / "label_audit_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

scope = pd.DataFrame([
    ("MCL", "MCL", "Supported provided target"),
    ("Baker's cyst", "Baker's", "Supported; does not cover all cyst types"),
    ("Effusion", "Effusion", "Supported provided target"),
    ("Synovitis", "Synovitis", "Supported; not a synovial-plica label"),
    ("Contusion", "Contusion", "Supported provided target"),
    ("Fracture", "Fracture", "Supported provided target"),
    ("PCL injury", "", "Unsupported; ACL is not PCL"),
    ("LCL injury", "", "Unsupported; MCL is not LCL"),
    ("Infrapatellar fat-pad injury", "", "Unsupported; no direct target"),
    ("Synovial plica", "", "Unsupported; no direct target"),
    ("General cyst detection", "", "Unsupported beyond the specific Baker's target"),
], columns=["finding", "dataset_target", "scope_status"])
scope.to_csv(OUTPUT / "target_scope.csv", index=False)
print(scope.to_string(index=False))

# %% [markdown]
# ## 2. Verify the existing multislice cache and folds
# Run Module 1's existing eight-slice cache and three-fold preparation cells first,
# or attach their private saved outputs and change WORK below. Avoid Run All if
# you only need to run this extension. A reset clears /kaggle/working.
# This experiment deliberately retains the baseline's complete-label cohort.
# If the audit finds partial labels, use a separate versioned cohort and rebuild
# both models' image caches/folds before comparing on that expanded cohort.

# %%
WORK = Path("/kaggle/working")
required = ["rsna_labeled_manifest.csv", "rsna_expert_multislice_224.npz",
            "rsna_expert_3fold_split.csv"]
missing = [name for name in required if not (WORK / name).is_file()]
if missing:
    raise FileNotFoundError(f"Run existing Module 1 preparation cells or set WORK to attached outputs: {missing}")
manifest = pd.read_csv(WORK / required[0], dtype={"StudyInstanceUID": "string"})
fold_table = pd.read_csv(WORK / required[2], dtype={"StudyInstanceUID": "string"})
for frame in (manifest, fold_table):
    if frame["StudyInstanceUID"].isna().any() or frame["StudyInstanceUID"].duplicated().any():
        raise ValueError("Duplicate or missing study identifiers in cache metadata.")
if set(manifest["StudyInstanceUID"]) != set(fold_table["StudyInstanceUID"]):
    raise ValueError("Manifest and folds contain different studies.")
manifest = manifest.drop(columns="fold", errors="ignore").merge(
    fold_table[["StudyInstanceUID", "fold"]], on="StudyInstanceUID",
    how="left", sort=False, validate="one_to_one")
with np.load(WORK / required[1], allow_pickle=False) as cache:
    images = cache["images"]
    y = cache["labels"].astype(np.float32)
if images.shape != (len(manifest), 3, 8, 224, 224) or images.dtype != np.uint8:
    raise ValueError(f"Expected baseline uint8 cache [N,3,8,224,224], got {images.shape}, {images.dtype}")
if y.shape != (len(manifest), len(TARGETS)) or not np.isfinite(y).all():
    raise ValueError("Invalid cached labels.")
if not np.array_equal(y, manifest[TARGETS].to_numpy(dtype=np.float32)):
    raise ValueError("Cached labels do not align with manifest rows.")
# Verify the source labels as well as manifest/cache agreement.
source = labels.set_index("StudyInstanceUID").reindex(manifest["StudyInstanceUID"])
if not np.array_equal(y, source[TARGETS].to_numpy(dtype=np.float32)):
    raise ValueError("Manifest does not match source labels.")
expected_ids = set(labels.loc[complete, "StudyInstanceUID"])
if set(manifest["StudyInstanceUID"]) != expected_ids:
    raise ValueError("Cohort changed: investigate exclusions before comparing to the baseline.")
if sorted(manifest["fold"].unique().tolist()) != [0, 1, 2]:
    raise ValueError("Expected existing three-fold protocol.")
fold_counts = []
for fold in range(3):
    for partition, selection in [("validation", manifest["fold"].eq(fold)),
                                 ("train", manifest["fold"].ne(fold))]:
        subset = y[selection.to_numpy()]
        if len(subset) == 0 or np.any(subset.sum(0) == 0) or np.any(subset.sum(0) == len(subset)):
            raise ValueError(f"Fold {fold} {partition} lacks a target class.")
        for i, target in enumerate(TARGETS):
            fold_counts.append({"fold": fold, "partition": partition, "target": target,
                                "positive": int(subset[:, i].sum()),
                                "negative": int(len(subset) - subset[:, i].sum())})
pd.DataFrame(fold_counts).to_csv(OUTPUT / "fold_class_counts.csv", index=False)
print("Verified existing cache and folds:", images.shape)
print("Legacy cache has no embedded study IDs: label checks cannot fully prove image identity.")
print("For stronger provenance, rebuild the cache with study_ids, targets and planes embedded.")

# %% [markdown]
# ## 3. Pretrained ResNet18 with multislice and three-plane inputs
# Each grayscale slice is repeated across RGB channels and receives ImageNet
# normalization. The original 224x224 MRI field of view is retained: no extra
# center crop. This is an intentional adaptation of the weights' preprocessing.
# A shared encoder produces 512 features per slice. Mean pooling across slices
# and concatenation across planes preserve the baseline's fusion design.
# Freeze the encoder first for this tiny cohort; train the head in the next stage.
# No random-weight fallback is permitted if the pretrained download fails.
# Reference: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

# %%
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiPlaneResNet18(nn.Module):
    def __init__(self, num_labels=12, num_planes=3, freeze_encoder=True, chunk_size=16):
        super().__init__()
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten())
        self.num_planes = num_planes
        self.freeze_encoder = freeze_encoder
        self.chunk_size = chunk_size
        self.head = nn.Sequential(nn.Linear(num_planes * 512, 64), nn.SiLU(),
                                  nn.Dropout(0.25), nn.Linear(64, num_labels))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(not freeze_encoder)
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained BatchNorm running statistics fixed with tiny MRI batches.
        self.encoder.eval()
        return self

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != self.num_planes or x.shape[2] < 1:
            raise ValueError("Expected [batch, planes, slices, height, width]")
        if x.dtype != torch.uint8:
            raise TypeError("Expected uint8 [0,255] cache input to prevent double scaling")
        batch, planes, slices, height, width = x.shape
        flat = x.reshape(batch * planes * slices, 1, height, width)
        features = []
        # Chunk before float/RGB conversion to bound temporary inference memory.
        for part in flat.split(self.chunk_size):
            part = part.float().div(255).repeat(1, 3, 1, 1)
            if (height, width) != (224, 224):
                part = F.interpolate(part, size=(224, 224), mode="bilinear", align_corners=False)
            part = (part - self.mean) / self.std
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
                features.append(self.encoder(part))
        per_slice = torch.cat(features).reshape(batch, planes, slices, 512)
        per_plane = per_slice.mean(dim=2)
        return self.head(per_plane.reshape(batch, planes * 512))


def masked_bce(logits, targets, pos_weight=None):
    """NaN means unknown; observed labels must be 0 or 1. No sigmoid before BCE."""
    if logits.shape != targets.shape:
        raise ValueError("Logits and target shapes differ")
    known = torch.isfinite(targets)
    if torch.isinf(targets).any() or not torch.all((targets[known] == 0) | (targets[known] == 1)):
        raise ValueError("Targets must be binary or NaN")
    if not known.any():
        raise ValueError("Batch has no observed labels; skip it in the sampler")
    clean = torch.where(known, targets, torch.zeros_like(targets))
    elementwise = F.binary_cross_entropy_with_logits(logits, clean,
                                                    pos_weight=pos_weight, reduction="none")
    return elementwise[known].mean()


def training_pos_weight(train_targets):
    """Pass only the current training fold, never validation targets."""
    positives = (train_targets == 1).sum(dim=0)
    negatives = (train_targets == 0).sum(dim=0)
    if torch.any(positives == 0) or torch.any(negatives == 0):
        raise ValueError("A training target lacks a class")
    return (negatives.float() / positives).clamp(1.0, 5.0)

# %% [markdown]
# ## 4. Model and loss smoke checks - no training results yet
# Enable Internet in Kaggle for the first ImageNet weights download. GPU is
# recommended for full MRI inference. A failed download stops this cell.

# %%
model = MultiPlaneResNet18(num_labels=len(TARGETS)).to(DEVICE)
model.eval()
with torch.no_grad():
    sample_logits = model(torch.from_numpy(images[:1]).to(DEVICE))
assert sample_logits.shape == (1, len(TARGETS))
assert torch.isfinite(sample_logits).all()
assert not any(p.requires_grad for p in model.encoder.parameters())

# This verifies that an unknown target contributes exactly zero gradient.
probe = torch.zeros((1, 3), requires_grad=True)
probe_targets = torch.tensor([[1.0, float("nan"), 0.0]])
masked_bce(probe, probe_targets).backward()
assert probe.grad[0, 1].item() == 0.0
assert probe.grad[0, 0].item() < 0 and probe.grad[0, 2].item() > 0
full_targets = torch.tensor([[1.0, 0.0, 1.0]])
assert torch.allclose(masked_bce(probe.detach(), full_targets),
                      F.binary_cross_entropy_with_logits(probe.detach(), full_targets))

# Confirm head gradients exist while encoder gradients remain absent.
model.train()
model.zero_grad(set_to_none=True)
logits = model(torch.from_numpy(images[:1]).to(DEVICE))
loss = masked_bce(logits, torch.from_numpy(y[:1]).to(DEVICE))
loss.backward()
assert any(p.grad is not None for p in model.head.parameters())
assert all(p.grad is None for p in model.encoder.parameters())
assert not model.encoder.training
model.zero_grad(set_to_none=True)
model.eval()

config = {
    "stage": "initialized_and_smoke_checked_not_trained",
    "architecture": "shared_ResNet18_mean_slice_pool_concat_planes_64_hidden",
    "weights": "ResNet18_Weights.IMAGENET1K_V1", "freeze_encoder": True,
    "targets": TARGETS, "planes": PLANES, "slices_per_plane": 8,
    "image_size": 224, "input_dtype": "uint8", "seed": SEED,
    "preprocessing": "repeat_gray_RGB; divide_255; ImageNet_mean_std; retain_224_FOV",
    "total_parameters": sum(p.numel() for p in model.parameters()),
    "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    "torch": torch.__version__, "torchvision": torchvision.__version__,
    "python": platform.python_version(), "device": str(DEVICE),
    "source_labels_sha256": hashlib.sha256((ROOT / "train.csv").read_bytes()).hexdigest(),
    "fold_file_sha256": hashlib.sha256((WORK / required[2]).read_bytes()).hexdigest(),
    "limitations": ["small labeled cohort", "study-level grouping only",
                    "legacy image cache lacks embedded IDs", "no independent test evaluation"],
}
(OUTPUT / "resnet18_config.json").write_text(json.dumps(config, indent=2))
torch.save({"state_dict": model.state_dict(), "config": config},
           OUTPUT / "resnet18_INITIALIZED_NOT_TRAINED.pt")
print("PASS: model forward/backward, frozen encoder, masked-label loss checks")
print("Device:", DEVICE, "logits:", tuple(logits.shape))
print("Parameters:", config["total_parameters"], "trainable:", config["trainable_parameters"])
print("Initialized model only. Next: train/evaluate on the fixed folds.")
print("Private outputs:", OUTPUT)
