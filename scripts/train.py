import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from model import ConcreteCrackCNN
from dataset import create_loaders


CHECKPOINTS = Path("checkpoints")
METRICS = Path("results/metrics")
FIGURES = Path("results/figures")

for folder in [
    CHECKPOINTS,
    METRICS,
    FIGURES
]:
    folder.mkdir(
        parents=True,
        exist_ok=True
    )


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    description=""
):

    training = optimizer is not None

    model.train(training)

    running_loss = 0.0

    all_labels = []
    all_probabilities = []

    progress = tqdm(
        loader,
        desc=description,
        leave=False
    )

    for images, labels in progress:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda"
            ):

                logits = model(images)

                loss = criterion(
                    logits,
                    labels
                )

            if training:

                scaler.scale(loss).backward()

                scaler.step(optimizer)

                scaler.update()

        running_loss += (
            loss.item() * images.size(0)
        )

        probabilities = torch.sigmoid(
            logits.detach().float()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    labels = np.array(all_labels)

    probabilities = np.array(
        all_probabilities
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {

        "loss": running_loss / len(loader.dataset),

        "accuracy": accuracy_score(
            labels, predictions
        ),

        "precision": precision_score(
            labels, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            labels, predictions,
            zero_division=0
        ),

        "f1": f1_score(
            labels, predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            labels, probabilities
        )
    }


def plot_history(history, name):

    df = pd.DataFrame(history)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    for ax, metric, title in zip(
        axes,
        ["loss", "accuracy", "f1"],
        ["Loss", "Accuracy", "F1 Score"]
    ):

        ax.plot(
            df["epoch"],
            df[f"train_{metric}"],
            marker="o",
            label="Training"
        )

        ax.plot(
            df["epoch"],
            df[f"val_{metric}"],
            marker="o",
            label="Validation"
        )

        ax.set_title(title)

        ax.set_xlabel("Epoch")

        ax.grid(alpha=0.3)

        ax.legend()

    plt.suptitle(
        f"Training History: {name}"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}_learning_curves.png",
        dpi=200
    )

    plt.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--name",
        default="baseline"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0001
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cuda":

        torch.backends.cudnn.benchmark = True

        torch.set_float32_matmul_precision(
            "high"
        )

    print("=" * 60)
    print("CONCRETE CRACK CNN TRAINING")
    print("=" * 60)

    print("Experiment:", args.name)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.lr)
    print("Dropout:", args.dropout)
    print("Weight decay:", args.weight_decay)
    print("Seed:", args.seed)

    print("\nLoading dataset...")

    train_loader, val_loader = create_loaders(
        batch_size=args.batch_size,
        num_workers=args.workers,
        seed=args.seed
    )

    print(
        "Training images:",
        len(train_loader.dataset)
    )

    print(
        "Validation images:",
        len(val_loader.dataset)
    )

    model = ConcreteCrackCNN(
        dropout=args.dropout
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda"
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "Trainable parameters:",
        parameters
    )

    best_f1 = -1.0

    best_epoch = 0

    no_improvement = 0

    history = []

    start_time = time.time()

    for epoch in range(
        1, args.epochs + 1
    ):

        epoch_start = time.time()

        print(
            f"\nEpoch {epoch}/{args.epochs}"
        )

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            description="Training"
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            description="Validation"
        )

        elapsed = (
            time.time() - epoch_start
        )

        row = {
            "epoch": epoch,
            "seconds": elapsed
        }

        row.update({
            f"train_{k}": v
            for k, v in train_metrics.items()
        })

        row.update({
            f"val_{k}": v
            for k, v in val_metrics.items()
        })

        history.append(row)

        pd.DataFrame(history).to_csv(
            METRICS / f"{args.name}_history.csv",
            index=False
        )

        print(
            f"Train loss: "
            f"{train_metrics['loss']:.4f} | "
            f"Accuracy: "
            f"{train_metrics['accuracy']:.4f} | "
            f"F1: "
            f"{train_metrics['f1']:.4f}"
        )

        print(
            f"Validation loss: "
            f"{val_metrics['loss']:.4f} | "
            f"Accuracy: "
            f"{val_metrics['accuracy']:.4f} | "
            f"F1: "
            f"{val_metrics['f1']:.4f} | "
            f"Recall: "
            f"{val_metrics['recall']:.4f} | "
            f"AUC: "
            f"{val_metrics['roc_auc']:.4f}"
        )

        print(
            f"Epoch time: {elapsed:.2f}s"
        )

        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]

            best_epoch = epoch

            no_improvement = 0

            torch.save({

                "model_state_dict":
                    model.state_dict(),

                "epoch": epoch,

                "config": vars(args),

                "validation_metrics":
                    val_metrics

            }, CHECKPOINTS /
                f"{args.name}_best.pt"
            )

            summary = {
                **vars(args),
                "best_epoch": best_epoch,
                "parameters": parameters,
                **{
                    f"val_{k}": v
                    for k, v in val_metrics.items()
                }
            }

            pd.DataFrame(
                [summary]
            ).to_csv(

                METRICS /
                f"{args.name}_summary.csv",

                index=False
            )

            print(
                "Best model checkpoint saved."
            )

        else:

            no_improvement += 1

        plot_history(
            history,
            args.name
        )

        if no_improvement >= args.patience:

            print("Early stopping triggered.")

            break

    total_time = time.time() - start_time

    print("\n" + "=" * 60)

    print("TRAINING COMPLETE")

    print("=" * 60)

    print("Experiment:", args.name)

    print("Best epoch:", best_epoch)

    print(
        f"Best validation F1: {best_f1:.4f}"
    )

    print(
        f"Total training time: {total_time:.2f}s"
    )

    print(
        "Checkpoint:",
        CHECKPOINTS /
        f"{args.name}_best.pt"
    )


if __name__ == "__main__":

    main()