import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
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


class MLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.hidden = nn.Linear(input_size, 128)
        self.relu = nn.ReLU()
        self.output = nn.Linear(128, num_classes)

    def forward(self, features):
        x = self.hidden(features)
        x = self.relu(x)
        scores = self.output(x)
        return scores


def train_model(model, train_loader, test_loader, train_epoch, device, model_path, epochs=20):
    learning_rate = 0.01
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    best_loss = float('inf')
    best_epoch = 0
    test_losses = []

    for epoch in range(epochs):
        print(f'EPOCH: {epoch}')

        model.train(True)
        train_epoch(model, train_loader, optimizer, loss_fn, device)

        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                scores = model(images)
                total_test_loss += loss_fn(scores, labels).item()

        test_loss = total_test_loss / len(test_loader)
        test_losses.append(test_loss)
        print(f'Epoch {epoch}: test loss {test_loss:.4f}')

        if test_loss < best_loss:
            best_loss = test_loss
            best_epoch = epoch
            torch.save(model.state_dict(), model_path)

    print(f'Best epoch: {best_epoch}, test loss {best_loss:.4f}')
    return test_losses, learning_rate


def evaluate(model, validation_loader, num_classes, device):
    all_predictions = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for images, labels in validation_loader:
            images = images.to(device)
            predictions = model(images).argmax(1).cpu()
            all_predictions.append(predictions)
            all_labels.append(labels)

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_predictions).numpy()
    labels = list(range(num_classes))

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)

    print('Accuracy:', accuracy)
    print('Macro precision:', precision)
    print('Macro recall:', recall)
    print('Macro F1:', f1)

    return y_true, y_pred


def save_confusion_matrix(y_true, y_pred, class_names, class_sizes, old_to_new, num_classes, out_dir):
    top_classes = []
    for old_class, _ in class_sizes.most_common(20):
        if old_class in old_to_new:
            top_classes.append(old_to_new[old_class])
    top_classes = sorted(top_classes)

    mask = np.isin(y_true, top_classes)
    y_true_top = y_true[mask]
    y_pred_top = y_pred[mask]

    other_class = num_classes
    y_pred_top = np.where(np.isin(y_pred_top, top_classes), y_pred_top, other_class)

    matrix_labels = top_classes + [other_class]
    cm = confusion_matrix(y_true_top, y_pred_top, labels=matrix_labels, normalize='true')

    display_labels = []
    for class_index in top_classes:
        display_labels.append(class_names[class_index])
    display_labels.append('Other')

    fig, ax = plt.subplots(figsize=(12, 10))
    display = ConfusionMatrixDisplay(cm, display_labels=display_labels)
    display.plot(ax=ax, cmap='Blues', values_format='.2f', xticks_rotation='vertical')
    ax.set_title('Row-normalized confusion matrix')
    fig.tight_layout()
    fig.savefig(out_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')


def save_loss_plot(test_losses, learning_rate, out_dir):
    epochs = range(len(test_losses))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(epochs, test_losses)
    ax.set_title(f'Test loss over time with lr={learning_rate}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Loss')
    fig.savefig(out_dir / 'loss_plot.png', dpi=300, bbox_inches='tight')


def save_grad_cam(model, validate_data, class_names, device, out_dir):
    image_indices = [0, 34, 68, 102]
    model.eval()

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    with GradCAM(model, [model.layer4[-1]]) as cam:
        for col, index in enumerate(image_indices):
            image, label = validate_data[index]
            image_batch = image[None].to(device)

            prediction = model(image_batch).argmax(1).item()
            targets = [ClassifierOutputTarget(prediction)]
            heatmap = cam(image_batch, targets)[0]

            rgb = image.permute(1, 2, 0).numpy()
            overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)

            axes[0, col].imshow(rgb)
            axes[0, col].set_title(f'True: {class_names[label]}')
            axes[1, col].imshow(overlay)
            axes[1, col].set_title(f'Predicted: {class_names[prediction]}')

    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_dir / 'grad_cam.png', dpi=300, bbox_inches='tight')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_20', action='store_true')
    parser.add_argument('--skip', action='store_true')
    args = parser.parse_args()

    resnet_args = [sys.argv[0]]
    if args.top_20:
        resnet_args.append('--top_20')
    if args.skip:
        resnet_args.append('--skip')
    sys.argv = resnet_args

    from ResNet import (
        Block,
        ResNet,
        class_names,
        class_sizes,
        loaded_test_data,
        loaded_training_data,
        loaded_validation_data,
        num_classes,
        old_to_new,
        train_epoch,
        validate_data,
    )

    if args.top_20:
        out_dir = Path(__file__).parent / 'results' / 'mlp' / 'top20'
    else:
        out_dir = Path(__file__).parent / 'results' / 'mlp' / 'all'
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / 'resnet34_mlp.pt'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using:', device)

    model = ResNet(Block, [3, 4, 6, 3], 3, num_classes)
    model.fc = MLP(512, num_classes)
    model = model.to(device)

    test_losses, learning_rate = train_model(
        model, loaded_training_data, loaded_test_data, train_epoch, device, model_path
    )

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    y_true, y_pred = evaluate(model, loaded_validation_data, num_classes, device)

    save_confusion_matrix(y_true, y_pred, class_names, class_sizes, old_to_new, num_classes, out_dir)
    save_loss_plot(test_losses, learning_rate, out_dir)
    save_grad_cam(model, validate_data, class_names, device, out_dir)


if __name__ == '__main__':
    main()
