import copy
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms.v2 as T

# Seed configuration for deterministic reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing on hardware device: {device}")


# =====================================================================
# SECTION 1: DATASETS, SPLITS & AUGMENTATION PIPELINES
# =====================================================================
print("\n--- [1/6] Loading CIFAR-10 Subsets & Transforms ---")
cifar_dataset = load_dataset("uoft-cs/cifar10")
class_names = cifar_dataset["train"].features["label"].names

shuffled_train = cifar_dataset["train"].shuffle(seed=42)
shuffled_test = cifar_dataset["test"].shuffle(seed=42)

# Subsets: 6000 train / 1000 val / 1000 test for rapid, reproducible lab benchmarking
train_subset = shuffled_train.select(range(0, 6000))
val_subset = shuffled_train.select(range(6000, 7000))
test_subset = shuffled_test.select(range(0, 1000))

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# Data augmentation for training: random crop with reflection padding + horizontal flip
train_transforms = T.Compose([
    T.ToImage(),
    T.RandomCrop(size=32, padding=4, padding_mode="reflect"),
    T.RandomHorizontalFlip(p=0.5),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])

eval_transforms = T.Compose([
    T.ToImage(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])


class CIFARSubset(Dataset):

    def __init__(self, subset, transform=None):
        self.images = subset["img"]
        self.labels = subset["label"]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.transform:
            img = self.transform(img)
        return img, label


train_ds = CIFARSubset(train_subset, transform=train_transforms)
val_ds = CIFARSubset(val_subset, transform=eval_transforms)
test_ds = CIFARSubset(test_subset, transform=eval_transforms)

BATCH_SIZE = 64
train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True
)


# =====================================================================
# SECTION 2: ARCHITECTURAL MODULES (PLAIN VS. RESIDUAL BLOCKS)
# =====================================================================
class PlainBlock(nn.Module):
    """Sequential 2-layer convolution block with BatchNorm without skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out)


class ResidualBlock(nn.Module):
    """Standard ResNet building block: F(x) + x."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity  # Residual skip connection
        return F.relu(out)


class BenchmarkCNN(nn.Module):
    """Configurable CNN allowing direct comparison between Plain and Residual topologies."""

    def __init__(self, block_type, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Deep stack of 4 blocks to observe gradient flow differences
        self.stage = nn.Sequential(
            block_type(32),
            block_type(32),
            block_type(32),
            block_type(32),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# =====================================================================
# SECTION 3: TRAINING & EVALUATION UTILITIES
# =====================================================================
def run_training_cycle(
    model,
    train_dl,
    val_dl,
    num_epochs=8,
    learning_rate=1e-3,
    weight_decay=1e-4,
):
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=learning_rate, weight_decay=weight_decay
    )

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, num_epochs + 1):
        # Training Phase
        model.train()
        running_train_loss, train_total = 0.0, 0
        for imgs, lbls in train_dl:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * lbls.size(0)
            train_total += lbls.size(0)

        # Validation Phase
        model.eval()
        running_val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.inference_mode():
            for imgs, lbls in val_dl:
                imgs, lbls = imgs.to(device), lbls.to(device)
                logits = model(imgs)
                loss = criterion(logits, lbls)

                running_val_loss += loss.item() * lbls.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == lbls).sum().item()
                val_total += lbls.size(0)

        epoch_tr_loss = running_train_loss / train_total
        epoch_va_loss = running_val_loss / val_total
        epoch_va_acc = val_correct / val_total

        history["train_loss"].append(epoch_tr_loss)
        history["val_loss"].append(epoch_va_loss)
        history["val_acc"].append(epoch_va_acc)

        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} | "
            f"Train Loss: {epoch_tr_loss:.4f} | "
            f"Val Loss: {epoch_va_loss:.4f} | "
            f"Val Acc: {epoch_va_acc:.2%}"
        )

    return history


def evaluate_test_set(model, test_dl):
    model.eval()
    correct, total = 0, 0
    with torch.inference_mode():
        for imgs, lbls in test_dl:
            imgs, lbls = imgs.to(device), lbls.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)
    return correct / total


# =====================================================================
# SECTION 4: LAB EXPERIMENT 1 - PLAIN VS. RESIDUAL NETWORKS
# =====================================================================
print("\n--- [2/6] Training Plain CNN ---")
plain_model = BenchmarkCNN(block_type=PlainBlock).to(device)
plain_history = run_training_cycle(
    plain_model, train_loader, val_loader, num_epochs=8
)
plain_test_acc = evaluate_test_set(plain_model, test_loader)

print("\n--- [3/6] Training Residual CNN ---")
res_model = BenchmarkCNN(block_type=ResidualBlock).to(device)
res_history = run_training_cycle(
    res_model, train_loader, val_loader, num_epochs=8
)
res_test_acc = evaluate_test_set(res_model, test_loader)

print(
    f"\nArchitecture Comparison -> Plain Test Acc: {plain_test_acc:.2%} | ResNet Test Acc: {res_test_acc:.2%}"
)

# Plotting Comparison Curves
epochs_range = range(1, 9)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, plain_history["val_loss"], label="Plain CNN Val Loss")
plt.plot(epochs_range, res_history["val_loss"], label="Residual CNN Val Loss")
plt.title("Plain vs. Residual: Validation Loss")
plt.xlabel("Epoch")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, plain_history["val_acc"], label="Plain CNN Val Acc")
plt.plot(epochs_range, res_history["val_acc"], label="Residual CNN Val Acc")
plt.title("Plain vs. Residual: Validation Accuracy")
plt.xlabel("Epoch")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# =====================================================================
# SECTION 5: LAB EXPERIMENT 2 - FROZEN EXTRACTION VS. FINE-TUNING
# =====================================================================
# Using ResNet-18 as a lightweight, standard pretrained backbone
def build_pretrained_resnet(mode="frozen"):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # CIFAR-10 has 32x32 images; modify initial conv to preserve spatial resolution
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()

    if mode == "frozen":
        # Freeze entire backbone
        for param in model.parameters():
            param.requires_grad = False
    elif mode == "fine_tune":
        # Freeze initial layers; leave layer4 (deepest features) and classifier trainable
        for param in model.parameters():
            param.requires_grad = False
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Re-initialize head for 10 classes
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 10)
    return model


print("\n--- [4/6] Pretrained ResNet-18: Frozen Feature Extraction ---")
frozen_net = build_pretrained_resnet(mode="frozen").to(device)
frozen_history = run_training_cycle(
    frozen_net, train_loader, val_loader, num_epochs=6, learning_rate=1e-3
)
frozen_acc = evaluate_test_set(frozen_net, test_loader)

print("\n--- [5/6] Pretrained ResNet-18: Partial Fine-Tuning (Layer4 + Head) ---")
finetuned_net = build_pretrained_resnet(mode="fine_tune").to(device)
# Lower learning rate for fine-tuning to protect pre-learned representations
finetuned_history = run_training_cycle(
    finetuned_net, train_loader, val_loader, num_epochs=6, learning_rate=2e-4
)
finetuned_acc = evaluate_test_set(finetuned_net, test_loader)

print(
    f"\nTransfer Learning -> Frozen Acc: {frozen_acc:.2%} | Fine-Tuned Acc: {finetuned_acc:.2%}"
)


# =====================================================================
# SECTION 6: INTERPRETABILITY - FEATURE MAPS & GRAD-CAM
# =====================================================================
print("\n--- [6/6] Visualizing Intermediate Feature Maps & Grad-CAM ---")

# 1. Feature Map Extraction
sample_img_raw = test_subset[0]["img"]
sample_tensor, sample_label = test_ds[0]
sample_tensor_batch = sample_tensor.unsqueeze(0).to(device)


def visualize_feature_maps(model, input_batch, num_maps=8):
    model.eval()
    with torch.no_grad():
        # Capture activations after initial conv layer
        stem_features = model.conv1(input_batch)  # shape: (1, 64, 32, 32)

    features = stem_features[0].cpu().numpy()
    fig, axes = plt.subplots(1, num_maps, figsize=(14, 2))
    for i in range(num_maps):
        axes[i].imshow(features[i], cmap="viridis")
        axes[i].axis("off")
        axes[i].set_title(f"Channel {i+1}", fontsize=8)
    plt.suptitle("Layer 1 Conv Feature Maps (ResNet-18)", y=1.05)
    plt.show()


visualize_feature_maps(finetuned_net, sample_tensor_batch)


# 2. Grad-CAM Engine
class GradCAM:

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.f_hook = target_layer.register_forward_hook(self._save_activations)
        self.b_hook = target_layer.register_full_backward_hook(
            self._save_gradients
        )

    def _save_activations(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradients(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate_heatmap(self, input_tensor, target_class=None):
        self.model.eval()
        self.model.zero_grad()

        input_tensor = input_tensor.clone().requires_grad_(True)
        logits = self.model(input_tensor)

        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        score = logits[0, target_class]
        score.backward()

        # Global average pool gradients -> channel weights
        alpha = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(alpha * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        # Upscale heatmap to image spatial dimensions (32x32)
        cam = F.interpolate(
            cam, size=(32, 32), mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()

        # Min-max normalization
        c_min, c_max = cam.min(), cam.max()
        return (
            (cam - c_min) / (c_max - c_min)
            if c_max > c_min
            else np.zeros_like(cam)
        )

    def cleanup(self):
        self.f_hook.remove()
        self.b_hook.remove()


# Execute Grad-CAM on 4 Test Samples
grad_cam_engine = GradCAM(finetuned_net, finetuned_net.layer4[-1].conv2)

fig, axes = plt.subplots(4, 3, figsize=(8, 10))
for i in range(4):
    raw_img = test_subset[i]["img"]
    img_t, lbl = test_ds[i]
    batch_t = img_t.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_idx = finetuned_net(batch_t).argmax(dim=1).item()

    cam = grad_cam_engine.generate_heatmap(batch_t, target_class=pred_idx)

    # Create overlay
    base_np = np.array(raw_img, dtype=np.float32) / 255.0
    heatmap_colored = plt.get_cmap("jet")(cam)[:, :, :3]
    blended = np.clip(0.55 * base_np + 0.45 * heatmap_colored, 0, 1)

    # Plot original, heatmap, and overlay
    axes[i, 0].imshow(raw_img)
    axes[i, 0].set_title(f"True: {class_names[lbl]}")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(cam, cmap="jet")
    axes[i, 1].set_title("Grad-CAM Heatmap")
    axes[i, 1].axis("off")

    color = "green" if pred_idx == lbl else "red"
    axes[i, 2].imshow(blended)
    axes[i, 2].set_title(f"Pred: {class_names[pred_idx]}", color=color)
    axes[i, 2].axis("off")

plt.tight_layout()
plt.show()

grad_cam_engine.cleanup()
