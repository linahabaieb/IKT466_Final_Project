import argparse
import copy
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# ResNet.py reads --skip itself when imported (adds the input shortcut).
from ResNet import Block, ResNet


# Settings
SCRIPT_PATH = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_PATH / "spectrograms"

EPOCHS = 30
BATCH_SIZE = 32
RESNET_LR = 0.01
SVM_LR = 0.01
REGULARIZATION = 0.01
RESNET_WEIGHT_DECAY = 1e-4
CAM_IMAGE_INDEX = 34

hinge_loss = nn.MultiMarginLoss(p=1, margin=1.0)


class RemappedSubset(Dataset):
    def __init__(self, image_dataset, indices, label_map):
        self.image_dataset = image_dataset
        self.indices = indices
        self.label_map = label_map

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        original_index = self.indices[position]
        image, old_label = self.image_dataset[original_index]
        return image, self.label_map[old_label]


class ResNetWithSVM(nn.Module):
    def __init__(self, resnet, num_classes):
        super().__init__()
        self.resnet = resnet
        self.resnet.fc = nn.Identity()
        self.svm = nn.Linear(512, num_classes)

    def forward(self, images):
        features = self.resnet.forward_features(images)
        return self.svm(features)


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            scores = model(images)
            total_loss += hinge_loss(scores, labels).item() * labels.size(0)

            # The predicted species is the one with the highest SVM score.
            all_predictions.append(scores.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())

    predictions = torch.cat(all_predictions)
    true_labels = torch.cat(all_labels)
    return total_loss / len(true_labels), predictions, true_labels


def plot_grad_cam(model, validate_data, class_names, device, output_path):
    model.eval()

    # Use image 34, or the last available image in a smaller validation set.
    index = min(CAM_IMAGE_INDEX, len(validate_data) - 1)
    image, true_label = validate_data[index]
    input_tensor = image.unsqueeze(0).to(device)

    with torch.no_grad():
        predicted_label = model(input_tensor).argmax(dim=1).item()

    # Grad-CAM needs gradients through both the SVM head and the ResNet.
    target_layer = model.resnet.layer4[-1].conv_layer2
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        true_cam = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(true_label)],
        )[0]

        if predicted_label == true_label:
            predicted_cam = true_cam
        else:
            predicted_cam = cam(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(predicted_label)],
            )[0]

    # The dataset uses ToTensor(), so the RGB values are already in [0, 1].
    rgb_image = image.permute(1, 2, 0).contiguous().cpu().numpy()
    true_overlay = show_cam_on_image(rgb_image, true_cam, use_rgb=True)
    predicted_overlay = show_cam_on_image(rgb_image, predicted_cam, use_rgb=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb_image)
    axes[0].set_title(f"Validation image {index}")

    axes[1].imshow(true_overlay)
    axes[1].set_title(f"Grad-CAM for true species\n{class_names[true_label]}")

    axes[2].imshow(predicted_overlay)
    axes[2].set_title(
        f"Grad-CAM for predicted species\n{class_names[predicted_label]}"
    )

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_top20_matrix(y_true, y_pred, top20_ids, class_names, output_path):
    # Include validation images whose true species belongs to the top 20.
    keep = np.isin(y_true, top20_ids)
    true_top = y_true[keep]
    pred_top = y_pred[keep]

    plot_labels = list(top20_ids)
    display_names = [class_names[i] for i in top20_ids]

    outside_top20 = ~np.isin(pred_top, top20_ids)
    if outside_top20.any():
        other_id = len(class_names)
        pred_top = np.where(outside_top20, other_id, pred_top)
        plot_labels.append(other_id)
        display_names.append("Other")

    matrix = confusion_matrix(
        true_top,
        pred_top,
        labels=plot_labels,
        normalize="true",
    )

    # Only the columns can include "Other" because true labels were filtered.
    matrix = matrix[:len(top20_ids), :]
    fig, ax = plt.subplots(figsize=(16, 13))

    if len(plot_labels) == len(top20_ids):
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=display_names,
        )
        display.plot(
            ax=ax,
            cmap="Blues",
            values_format=".2f",
            xticks_rotation=90,
            colorbar=False,
            im_kw={"vmin": 0, "vmax": 1},
        )
    else:
        # The extra prediction column makes this matrix rectangular.
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(display_names)), labels=display_names, rotation=90)
        ax.set_yticks(range(len(top20_ids)), labels=display_names[:-1])

        for row, values in enumerate(matrix):
            for col, value in enumerate(values):
                ax.text(
                    col, row, f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.5 else "black",
                    fontsize=8,
                )

    ax.set_xlabel("Predicted species")
    ax.set_ylabel("True species")
    ax.set_title("ResNet34 + SVM (from scratch): row-normalized confusion matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_loss(train_losses, test_losses, best_epoch, output_path):
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(epochs, train_losses, marker="o", label="Train hinge loss")
    ax.plot(epochs, test_losses, marker="o", label="Test hinge loss")
    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label=f"Best epoch {best_epoch}",
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean hinge loss per image")
    ax.set_title("ResNet34 + SVM (from scratch) loss per epoch")
    ax.set_xticks(list(epochs))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def main():
    parser = argparse.ArgumentParser()
    # Same flags as ResNet.py, which also reads the command line when imported.
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--top_20", action="store_true")
    parser.add_argument("--weighted", action="store_true")  # accepted, not used in this script
    parser.add_argument("--skip", action="store_true")      # ResNet.py adds the input shortcut
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    class_sizes = Counter(dataset.targets)
    most_common_ids = [class_id for class_id, _ in class_sizes.most_common(20)]

    if args.top_20:
        usable_class_ids = sorted(most_common_ids)
    else:
        usable_class_ids = sorted(
            class_id for class_id, count in class_sizes.items() if count > 10
        )

    old_to_new = {
        old_id: new_id for new_id, old_id in enumerate(usable_class_ids)
    }
    class_names = [dataset.classes[old_id] for old_id in usable_class_ids]
    num_classes = len(class_names)

    # Use the same remapped IDs for the matrix as the model uses for prediction.
    top20_ids = sorted(
        old_to_new[old_id] for old_id in most_common_ids if old_id in old_to_new
    )

    usable_indices = [
        index for index, label in enumerate(dataset.targets)
        if label in old_to_new
    ]
    mapped_labels = [old_to_new[dataset.targets[i]] for i in usable_indices]

    train_indices, temp_indices, _, temp_labels = train_test_split(
        usable_indices,
        mapped_labels,
        train_size=0.7,
        random_state=42,
        stratify=mapped_labels,
    )
    test_indices, validate_indices = train_test_split(
        temp_indices,
        train_size=0.67,
        random_state=42,
        stratify=temp_labels,
    )

    train_data = RemappedSubset(dataset, train_indices, old_to_new)
    test_data = RemappedSubset(dataset, test_indices, old_to_new)
    validate_data = RemappedSubset(dataset, validate_indices, old_to_new)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    validate_loader = DataLoader(validate_data, batch_size=BATCH_SIZE, shuffle=False)

    mode = "top20" if args.top_20 else "all"
    skip_tag = "skip" if args.skip else "noskip"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"resnet_svm_scratch_{mode}_{skip_tag}_{timestamp}"
    checkpoint_path = SCRIPT_PATH / f"{run_name}.pt"

    print(f"Mode: {mode} | Skip: {args.skip} | SVM classes: {num_classes}")
    print(f"Train: {len(train_data)}  Test: {len(test_data)}  Validate: {len(validate_data)}")

    
    resnet = ResNet(Block, [3, 4, 6, 3], 3, num_classes)
    model = ResNetWithSVM(resnet, num_classes).to(device)

    optimizer = torch.optim.SGD(
        [
            {
                "params": model.resnet.parameters(),
                "lr": RESNET_LR,
                "weight_decay": RESNET_WEIGHT_DECAY,
            },
            {"params": model.svm.parameters(), "lr": SVM_LR},
        ],
        momentum=0.9,
    )

    train_losses = []
    test_losses = []
    best_test_loss = float("inf")
    best_epoch = None
    best_weights = None  # copy of the best epoch's weights, kept in memory

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_hinge_sum = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            scores = model(images)

            batch_hinge = hinge_loss(scores, labels)
            weight_penalty = model.svm.weight.square().sum()
            loss = batch_hinge + REGULARIZATION * weight_penalty

            loss.backward()
            optimizer.step()

            # Plot hinge loss only, since test loss also excludes the penalty.
            train_hinge_sum += batch_hinge.item() * labels.size(0)

        train_loss = train_hinge_sum / len(train_data)
        test_loss, _, _ = evaluate(model, test_loader, device)

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        print(
            f"Epoch {epoch}/{EPOCHS}  "
            f"train hinge loss: {train_loss:.4f}  "
            f"test hinge loss: {test_loss:.4f}"
        )

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())  # kept in memory
            torch.save(best_weights, checkpoint_path)          # saved to file, never read back
            print(f"  Saved best weights at epoch {epoch}: {checkpoint_path.name}")

    if best_epoch is None:
        raise RuntimeError("Training finished without a valid best epoch.")

    # Go back to the best epoch's weights from memory (no file is read).
    model.load_state_dict(best_weights)

    _, predictions, true_labels = evaluate(model, validate_loader, device)
    y_pred = predictions.numpy()
    y_true = true_labels.numpy()
    labels = list(range(num_classes))

    print(f"\nBest epoch: {best_epoch} | Test hinge loss: {best_test_loss:.4f}")
    print("First actual species:   ", class_names[y_true[0]])
    print("First predicted species:", class_names[y_pred[0]])
    print("Accuracy:       ", accuracy_score(y_true, y_pred))
    print("Macro precision:", precision_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    ))
    print("Macro recall:   ", recall_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    ))
    print("Macro F1:       ", f1_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    ))

    loss_path = SCRIPT_PATH / f"{run_name}_loss.png"
    matrix_path = SCRIPT_PATH / f"{run_name}_top20_matrix.png"
    cam_path = SCRIPT_PATH / f"{run_name}_gradcam.png"

    plot_loss(train_losses, test_losses, best_epoch, loss_path)
    plot_top20_matrix(y_true, y_pred, top20_ids, class_names, matrix_path)
    plot_grad_cam(model, validate_data, class_names, device, cam_path)

    for path in (checkpoint_path, loss_path, matrix_path, cam_path):
        print(f"Saved: {path}")

    plt.show()


if __name__ == "__main__":
    main()