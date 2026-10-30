import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2 as T

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =====================================================================
# PART 1: NumPy 2D Convolution and Max-Pooling Verified Against PyTorch
# =====================================================================
print("\n===== PART 1: NumPy Manual Convolution & Max-Pooling =====")


def convolve2d(input_matrix, kernel, stride=1, padding=0):
    if padding > 0:
        input_matrix = np.pad(
            input_matrix, padding, mode="constant", constant_values=0
        )

    in_h, in_w = input_matrix.shape
    k_h, k_w = kernel.shape

    out_h = (in_h - k_h) // stride + 1
    out_w = (in_w - k_w) // stride + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    for r in range(out_h):
        for c in range(out_w):
            r_start = r * stride
            c_start = c * stride
            window = input_matrix[
                r_start : r_start + k_h, c_start : c_start + k_w
            ]
            output[r, c] = np.sum(window * kernel)
    return output


def max_pool2d(input_matrix, pool_size=2, stride=2):
    in_h, in_w = input_matrix.shape

    out_h = (in_h - pool_size) // stride + 1
    out_w = (in_w - pool_size) // stride + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    for r in range(out_h):
        for c in range(out_w):
            r_start = r * stride
            c_start = c * stride
            window = input_matrix[
                r_start : r_start + pool_size, c_start : c_start + pool_size
            ]
            output[r, c] = np.max(window)
    return output


# Verify Convolution against PyTorch
small_input = np.array(
    [
        [1, 2, 3, 0, 1],
        [0, 1, 2, 3, 1],
        [1, 0, 1, 2, 2],
        [2, 1, 0, 1, 3],
        [3, 2, 1, 0, 1],
    ],
    dtype=np.float32,
)

edge_kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)

numpy_conv = convolve2d(small_input, edge_kernel)
torch_conv = (
    F.conv2d(
        torch.tensor(small_input).unsqueeze(0).unsqueeze(0),
        torch.tensor(edge_kernel).unsqueeze(0).unsqueeze(0),
    )
    .squeeze()
    .numpy()
)
print("NumPy Conv Output:\n", numpy_conv)
print("PyTorch Conv Output:\n", torch_conv)
print("Convolution Match:", np.allclose(numpy_conv, torch_conv))

# Verify Max-Pooling against PyTorch
pool_input = np.array(
    [[1, 3, 2, 4], [5, 6, 1, 2], [7, 2, 9, 0], [1, 8, 3, 4]], dtype=np.float32
)

numpy_pool = max_pool2d(pool_input, pool_size=2, stride=2)
torch_pool = (
    F.max_pool2d(
        torch.tensor(pool_input).unsqueeze(0).unsqueeze(0),
        kernel_size=2,
        stride=2,
    )
    .squeeze()
    .numpy()
)
print("NumPy Max-Pool Output:\n", numpy_pool)
print("PyTorch Max-Pool Output:\n", torch_pool)
print("Max-Pool Match:", np.allclose(numpy_pool, torch_pool))


# =====================================================================
# PART 2: Kernel Size, Stride, and Padding Verification
# Formula: Output = (Input + 2*Padding - Kernel) // Stride + 1
# =====================================================================
print("\n===== PART 2: Spatial Dimension Grid Tests =====")
test_input = np.arange(49, dtype=np.float32).reshape(7, 7)
in_dim = test_input.shape[0]

settings_to_try = [
    (3, 1, 0),
    (5, 1, 0),
    (3, 2, 0),
    (3, 1, 1),
    (3, 2, 1),
    (5, 1, 2),
]

for kernel_size, stride, padding in settings_to_try:
    test_kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
    predicted_size = (in_dim + 2 * padding - kernel_size) // stride + 1
    actual_output = convolve2d(
        test_input, test_kernel, stride=stride, padding=padding
    )
    print(
        f"Kernel={kernel_size}, Stride={stride}, Padding={padding} -> "
        f"Predicted: {predicted_size}x{predicted_size}, "
        f"Actual: {actual_output.shape[0]}x{actual_output.shape[1]}"
    )


# =====================================================================
# PART 3: Hugging Face CIFAR-10 Subsets & Data Augmentation
# =====================================================================
print("\n===== PART 3: Loading Data & Setting Up Augmentations =====")
cifar_dataset = load_dataset("uoft-cs/cifar10")
class_names = cifar_dataset["train"].features["label"].names
print("Classes:", class_names)

shuffled_train = cifar_dataset["train"].shuffle(seed=42)
shuffled_test = cifar_dataset["test"].shuffle(seed=42)

# Subsets (10k train / 2k val / 2k test)
train_subset = shuffled_train.select(range(0, 10000))
val_subset = shuffled_train.select(range(10000, 12000))
test_subset = shuffled_test.select(range(0, 2000))

print(
    f"Sizes -> Train: {len(train_subset)}, Val: {len(val_subset)}, Test: {len(test_subset)}"
)

# CIFAR-10 Channel Normalization Statistics
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# Augmentations applied on-the-fly during training
train_transforms = T.Compose([
    T.ToImage(),
    T.RandomCrop(size=32, padding=4, padding_mode="reflect"),
    T.RandomHorizontalFlip(p=0.5),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])

# Deterministic transforms for validation and test sets
eval_transforms = T.Compose([
    T.ToImage(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])


class CIFARDatasetWrapper(Dataset):

    def __init__(self, hf_subset, transform=None):
        self.images = hf_subset["img"]
        self.labels = hf_subset["label"]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.transform:
            img = self.transform(img)
        return img, label


train_ds = CIFARDatasetWrapper(train_subset, transform=train_transforms)
val_ds = CIFARDatasetWrapper(val_subset, transform=eval_transforms)
test_ds = CIFARDatasetWrapper(test_subset, transform=eval_transforms)

batch_size = 64
train_loader = DataLoader(
    train_ds, batch_size=batch_size, shuffle=True, pin_memory=True
)
val_loader = DataLoader(
    val_ds, batch_size=batch_size, shuffle=False, pin_memory=True
)
test_loader = DataLoader(
    test_ds, batch_size=batch_size, shuffle=False, pin_memory=True
)


# =====================================================================
# PART 4: CNN Architecture Definition
# =====================================================================
print("\n===== PART 4: Defining CNN Model =====")


class BasicCNN(nn.Module):

    def __init__(self, number_of_classes=10):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, number_of_classes),
        )

    def forward(self, x):
        features = self.conv_layers(x)
        class_scores = self.classifier_layers(features)
        return class_scores


cnn_model = BasicCNN(number_of_classes=10).to(device)
total_parameters = sum(p.numel() for p in cnn_model.parameters())
print(f"Total Model Parameters: {total_parameters:,}")


# =====================================================================
# PART 5: Training & Validation Loop
# =====================================================================
print("\n===== PART 5: Model Training =====")
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    cnn_model.parameters(), lr=0.001, weight_decay=1e-4
)


def run_one_epoch(model, data_loader, training):
    model.train() if training else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_images = 0

    with torch.set_grad_enabled(training):
        for batch_images, batch_labels in data_loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)

            class_scores = model(batch_images)
            loss = loss_function(class_scores, batch_labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch_labels.size(0)
            predicted_classes = class_scores.argmax(dim=1)
            total_correct += (predicted_classes == batch_labels).sum().item()
            total_images += batch_labels.size(0)

    return total_loss / total_images, total_correct / total_images


number_of_epochs = 15
training_history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": [],
}

for epoch in range(1, number_of_epochs + 1):
    train_loss, train_accuracy = run_one_epoch(
        cnn_model, train_loader, training=True
    )
    val_loss, val_accuracy = run_one_epoch(cnn_model, val_loader, training=False)

    training_history["train_loss"].append(train_loss)
    training_history["train_accuracy"].append(train_accuracy)
    training_history["val_loss"].append(val_loss)
    training_history["val_accuracy"].append(val_accuracy)

    print(
        f"Epoch {epoch:2d}/{number_of_epochs:2d} | "
        f"Train Loss: {train_loss:.3f}, Train Acc: {train_accuracy:.3f} | "
        f"Val Loss: {val_loss:.3f}, Val Acc: {val_accuracy:.3f}"
    )


# =====================================================================
# PART 6: Evaluation & Visualization
# =====================================================================
print("\n===== PART 6: Evaluation & Plotting =====")

# 1. Plot Loss & Accuracy Curves
epoch_numbers = range(1, number_of_epochs + 1)
fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

ax_loss.plot(epoch_numbers, training_history["train_loss"], label="Train")
ax_loss.plot(epoch_numbers, training_history["val_loss"], label="Validation")
ax_loss.set_title("Cross-Entropy Loss")
ax_loss.set_xlabel("Epoch")
ax_loss.legend()

ax_acc.plot(epoch_numbers, training_history["train_accuracy"], label="Train")
ax_acc.plot(epoch_numbers, training_history["val_accuracy"], label="Validation")
ax_acc.set_title("Classification Accuracy")
ax_acc.set_xlabel("Epoch")
ax_acc.legend()

plt.tight_layout()
plt.show()

# 2. Test Set Evaluation
cnn_model.eval()
all_predictions = []
all_true_labels = []

with torch.inference_mode():
    for batch_images, batch_labels in test_loader:
        class_scores = cnn_model(batch_images.to(device))
        all_predictions.extend(class_scores.argmax(dim=1).cpu().numpy())
        all_true_labels.extend(batch_labels.numpy())

all_predictions = np.array(all_predictions)
all_true_labels = np.array(all_true_labels)
test_accuracy = (all_predictions == all_true_labels).mean()
print(f"Final Test Accuracy: {test_accuracy:.3%}")

# 3. Confusion Matrix
confusion_matrix = np.zeros((10, 10), dtype=int)
for true_label, predicted_label in zip(all_true_labels, all_predictions):
    confusion_matrix[true_label, predicted_label] += 1

plt.figure(figsize=(8, 7))
plt.imshow(confusion_matrix, cmap="Blues")
plt.xticks(range(10), class_names, rotation=45)
plt.yticks(range(10), class_names)
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.title(f"Confusion Matrix (Test Accuracy: {test_accuracy:.2%})")

for row in range(10):
    for col in range(10):
        plt.text(
            col,
            row,
            confusion_matrix[row, col],
            ha="center",
            va="center",
            fontsize=8,
            color="black",
        )
plt.colorbar()
plt.tight_layout()
plt.show()

# 4. Prediction Visualizations (Green = Correct, Red = Wrong)
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for image_index, axis in enumerate(axes.flatten()):
    original_image = test_subset[image_index]["img"]
    predicted_name = class_names[all_predictions[image_index]]
    true_name = class_names[all_true_labels[image_index]]
    title_color = "green" if predicted_name == true_name else "red"

    axis.imshow(original_image)
    axis.set_title(
        f"Pred: {predicted_name}\nTrue: {true_name}",
        color=title_color,
        fontsize=9,
    )
    axis.axis("off")

plt.tight_layout()
plt.show()
