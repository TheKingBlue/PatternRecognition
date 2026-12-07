import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import VGG16_Weights, vgg16

from train_vgg16_scratch import (
    PlantImages,
    classification_metrics,
    image_digest,
    run_epoch,
    save_figures,
    unique_evaluation_images,
)


CLASSES = ("amaryllis_flower", "bromeliad", "Echinacea")
IMAGENET_WEIGHTS = VGG16_Weights.IMAGENET1K_V1
PROJECT_DIR = Path(__file__).resolve().parent


def build_model(weights=None):
    model = vgg16(weights=weights, init_weights=False)
    model.features.requires_grad_(False)
    model.avgpool = nn.AdaptiveAvgPool2d(1)
    model.classifier = nn.Linear(512, len(CLASSES))
    return model


@torch.no_grad()
def extract_features(model, images, batch_size, device, split):
    model.eval()
    loader = DataLoader(images, batch_size=batch_size)
    features, labels = [], []
    for batch_number, (batch, targets) in enumerate(loader, start=1):
        pooled = model.avgpool(model.features(batch.to(device))).flatten(1)
        features.append(pooled.cpu())
        labels.append(targets)
        if batch_number % 10 == 0 or batch_number == len(loader):
            print(f"{split} features: {batch_number}/{len(loader)} batches", flush=True)
    return TensorDataset(torch.cat(features), torch.cat(labels))


@torch.no_grad()
def evaluate(classifier, test_features, device):
    classifier.eval()
    features, actual = test_features.tensors
    predicted = classifier(features.to(device)).argmax(dim=1).cpu()
    return classification_metrics(actual, predicted, CLASSES)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a three-class classifier on frozen ImageNet VGG16 features.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data" / "Plant_Data",
                        help="Folder containing train, valid, and test")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "vgg16",
                        help="Folder for the model, metrics, and figures")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Optimizer step size")
    parser.add_argument("--batch-size", type=int, default=16, help="Images or features per batch")
    parser.add_argument("--epochs", type=int, default=20, help="Classifier training epochs")
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam", help="Optimizer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Device used for feature extraction and training")
    parser.add_argument("--cpu-threads", type=int, help="Override the PyTorch CPU thread count")
    args = parser.parse_args()
    if not args.learning_rate > 0 or min(args.batch_size, args.epochs) < 1:
        parser.error("Learning rate, batch size, and epochs must be positive.")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("CPU threads must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} with {torch.get_num_threads()} CPU threads", flush=True)

    transform = IMAGENET_WEIGHTS.transforms()
    train_images = PlantImages(args.data_dir / "train", class_names=CLASSES, transform=transform)
    valid_source = PlantImages(args.data_dir / "valid", class_names=CLASSES, transform=transform)
    seen = {image_digest(path) for path, _ in train_images.samples}
    valid_images = unique_evaluation_images(valid_source, seen, "valid")
    model = build_model(IMAGENET_WEIGHTS).to(device)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {frozen:,} frozen, {trainable:,} trainable", flush=True)

    train_features = extract_features(model, train_images, args.batch_size, device, "train")
    valid_features = extract_features(model, valid_images, args.batch_size, device, "valid")
    train_loader = DataLoader(train_features, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_features, batch_size=args.batch_size)
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[args.optimizer]
    optimizer = optimizer_class(model.classifier.parameters(), lr=args.learning_rate)

    history = []
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model.classifier, train_loader, loss_fn, device, optimizer)
        valid = run_epoch(model.classifier, valid_loader, loss_fn, device)
        history.append({"epoch": epoch, "train": train, "valid": valid})
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train['loss']:.4f}, accuracy {train['accuracy']:.2%} | "
            f"valid loss {valid['loss']:.4f}, accuracy {valid['accuracy']:.2%}",
            flush=True,
        )

    test_source = PlantImages(args.data_dir / "test", class_names=CLASSES, transform=transform)
    test_images = unique_evaluation_images(test_source, seen, "test")
    test_features = extract_features(model, test_images, args.batch_size, device, "test")
    test = evaluate(model.classifier, test_features, device)
    results = {
        "class_names": list(CLASSES),
        "split_sizes": {"train": len(train_images), "valid": len(valid_images), "test": len(test_images)},
        "exact_duplicates_excluded": {
            "valid": len(valid_source) - len(valid_images),
            "test": len(test_source) - len(test_images),
        },
        "imagenet_weights": IMAGENET_WEIGHTS.name,
        "parameters": {"frozen": frozen, "trainable": trainable},
        "config": {**vars(args), "device": device, "cpu_threads": torch.get_num_threads()},
        "history": history,
        "test": test,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.cpu().state_dict(), "class_names": list(CLASSES),
         "imagenet_weights": IMAGENET_WEIGHTS.name},
        args.output_dir / "plant_vgg16.pt",
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8"
    )
    save_figures(args.output_dir, history, test["confusion_matrix"], class_names=CLASSES)
    macro = test["macro_average"]
    print(f"Test accuracy {test['accuracy']:.2%} | macro precision {macro['precision']:.4f}, "
          f"recall {macro['recall']:.4f}, F1 {macro['f1']:.4f}", flush=True)
    print(f"Saved results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
