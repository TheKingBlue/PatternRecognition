import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
VGG_BLOCK_DEPTHS = (2, 2, 3, 3, 3)
VGG_FILTERS = (64, 128, 256, 512, 512)
IMAGE_SIZE = 224
SEED = 42


def class_folder_key(name):
    # The dataset uses almond/Almond and coconut_/coconut across splits.
    key = name.casefold()
    return "coconut" if key == "coconut_" else key


class PlantImages(ImageFolder):
    def __init__(self, root, *, class_names=None, transform=None):
        self.class_names = None if class_names is None else tuple(class_names)
        super().__init__(root, transform=transform)

    def find_classes(self, directory):
        if self.class_names is None:
            return super().find_classes(directory)

        # Use the same class indices for every split.
        folders = {}
        for path in Path(directory).iterdir():
            if path.is_dir():
                folders.setdefault(class_folder_key(path.name), []).append(path.name)
        index = {}
        for label, name in enumerate(self.class_names):
            matches = folders.get(class_folder_key(name), [])
            if not matches:
                raise FileNotFoundError(f"Missing class folder for {name} in {directory}")
            if len(matches) > 1 or matches[0] in index:
                raise ValueError(f"Ambiguous class folder for {name} in {directory}: {matches}")
            index[matches[0]] = label
        return list(self.class_names), index


def image_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).digest()


def unique_evaluation_images(images, seen, split):
    indices = []
    labels = set()
    for index, (path, label) in enumerate(images.samples):
        digest = image_digest(path)
        if digest not in seen:
            indices.append(index)
            labels.add(label)
            seen.add(digest)
    if len(labels) != len(images.classes):
        raise ValueError(f"{split} must have images for every class after duplicate removal.")
    print(f"{split}: kept {len(indices)}/{len(images)} images after duplicate removal", flush=True)
    return Subset(images, indices)


def run_epoch(classifier, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    classifier.train(training)
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            logits = classifier(features)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += (logits.argmax(dim=1) == labels).sum().item()
    size = len(loader.dataset)
    return {"loss": total_loss / size, "accuracy": correct / size}


def classification_metrics(actual, predicted, class_names):
    num_classes = len(class_names)
    matrix = torch.bincount(
        actual * num_classes + predicted, minlength=num_classes**2
    ).reshape(num_classes, num_classes)

    per_class = {}
    for label, name in enumerate(class_names):
        true_positives = matrix[label, label].item()
        support = matrix[label].sum().item()
        assigned = matrix[:, label].sum().item()
        precision = true_positives / assigned if assigned else 0.0
        recall = true_positives / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision, "recall": recall, "f1": f1, "support": support
        }
    return {
        "accuracy": matrix.trace().item() / len(actual),
        "macro_average": {
            metric: sum(row[metric] for row in per_class.values()) / num_classes
            for metric in ("precision", "recall", "f1")
        },
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def save_figures(output_dir, history, matrix=None, *, class_names):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split, label in (("train", "Training"), ("valid", "Validation")):
            axis.plot(epochs, [row[split][metric] for row in history], ".-", label=label)
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    axes[1].set_ylim(0, 1.02)
    fig.savefig(output_dir / "learning_curves.png", dpi=150)
    plt.close(fig)

    if matrix is None:
        return

    width = min(24, max(6, len(class_names) / 2))
    fig, axis = plt.subplots(figsize=(width, width - 1), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Blues", vmin=0)
    ticks = range(len(class_names))
    axis.set_xticks(ticks, class_names, rotation=45, ha="right")
    axis.set_yticks(ticks, class_names)
    axis.set(xlabel="Predicted class", ylabel="True class", title="Test confusion matrix")
    for row, counts in enumerate(matrix):
        for column, count in enumerate(counts):
            color = "white" if count > heatmap.norm.vmax / 2 else "black"
            if count or len(class_names) <= 10:
                axis.text(column, row, count, ha="center", va="center", color=color)
    fig.colorbar(heatmap, ax=axis, label="Images")
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def build_model(filters, num_classes):
    layers = []
    in_channels = 3
    for out_channels, depth in zip(filters, VGG_BLOCK_DEPTHS, strict=True):
        for _ in range(depth):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
            ])
            in_channels = out_channels
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

    layers.append(nn.Flatten())
    in_features = in_channels * 7 * 7  # Five pools reduce a 224 x 224 input to 7 x 7.
    for _ in range(2):
        layers.extend([nn.Linear(in_features, 4096), nn.ReLU(), nn.Dropout(p=0.5)])
        in_features = 4096
    layers.append(nn.Linear(in_features, num_classes))

    for layer in layers:
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, mean=0, std=0.01)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a VGG16 plant classifier from random initialization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--filters", type=int, nargs=5, default=VGG_FILTERS,
                        help="Five filter counts, one per VGG16 block")
    parser.add_argument("--classes", nargs="+",
                        help="Choose at least two plant classes (default: all training folders)")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data" / "Plant_Data",
                        help="Folder containing train, valid, and test")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "cnn",
                        help="New folder for this run")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Initial SGD learning rate")
    parser.add_argument("--batch-size", type=int, default=32, help="Images per batch")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Device")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate on test after training the chosen configuration")
    args = parser.parse_args()

    if min(*args.filters, args.batch_size, args.epochs) < 1:
        parser.error("Filter counts, batch size, and epochs must be positive.")
    if args.classes is not None and (len(args.classes) < 2 or len(set(args.classes)) != len(args.classes)):
        parser.error("--classes must list at least two distinct folder names.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    if args.output_dir.exists():
        parser.error("Choose a new --output-dir for this run.")
    return args


@torch.no_grad()
def evaluate_test(model, loader, device, class_names):
    model.eval()
    actual, predicted = [], []
    for images, labels in loader:
        actual.append(labels)
        predicted.append(model(images.to(device)).argmax(dim=1).cpu())
    return classification_metrics(torch.cat(actual), torch.cat(predicted), class_names)


def main():
    args = parse_args()
    torch.manual_seed(SEED)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
    ])
    train_images = PlantImages(args.data_dir / "train", class_names=args.classes, transform=transform)
    class_names = train_images.classes
    if len(class_names) < 2:
        raise ValueError("The training split must contain at least two classes.")
    valid_source = PlantImages(args.data_dir / "valid", class_names=class_names, transform=transform)
    seen = {image_digest(path) for path, _ in train_images.samples}
    valid_images = unique_evaluation_images(valid_source, seen, "valid")
    train_loader = DataLoader(train_images, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_images, batch_size=args.batch_size)

    architecture = {"filters": list(args.filters), "num_classes": len(class_names)}
    model = build_model(**architecture).to(device)
    trainable = sum(parameter.numel() for parameter in model.parameters())
    print(f"Using {device} | {trainable:,} trainable parameters, 0 frozen", flush=True)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=0.0005
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.1, patience=2, min_lr=args.learning_rate * 0.001
    )
    loss_fn = nn.CrossEntropyLoss()
    args.output_dir.mkdir(parents=True)

    history = []
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, train_loader, loss_fn, device, optimizer)
        valid = run_epoch(model, valid_loader, loss_fn, device)
        scheduler.step(valid["accuracy"])
        history.append({"epoch": epoch, "learning_rate": learning_rate, "train": train, "valid": valid})
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train['loss']:.4f}, accuracy {train['accuracy']:.2%} | "
            f"valid loss {valid['loss']:.4f}, accuracy {valid['accuracy']:.2%}",
            flush=True,
        )

    results = {
        "class_names": class_names,
        "parameters": {"trainable": trainable, "frozen": 0},
        "split_sizes": {"train": len(train_images), "valid": len(valid_images)},
        "exact_duplicates_excluded": {"valid": len(valid_source) - len(valid_images)},
        "config": {**vars(args), "device": device, "image_size": IMAGE_SIZE, "seed": SEED},
        "history": history,
    }
    matrix = None
    if args.evaluate_test:
        test_source = PlantImages(args.data_dir / "test", class_names=class_names, transform=transform)
        test_images = unique_evaluation_images(test_source, seen, "test")
        test_loader = DataLoader(test_images, batch_size=args.batch_size)
        test = evaluate_test(model, test_loader, device, class_names)
        results["test"] = test
        results["split_sizes"]["test"] = len(test_images)
        results["exact_duplicates_excluded"]["test"] = len(test_source) - len(test_images)
        matrix = test["confusion_matrix"]
        print(f"Test accuracy {test['accuracy']:.2%}", flush=True)

    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "class_names": class_names,
        "architecture": architecture,
        "image_size": IMAGE_SIZE,
    }, args.output_dir / "plant_cnn.pt")
    (args.output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8"
    )
    save_figures(args.output_dir, history, matrix, class_names=class_names)
    print(f"Saved results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
