import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

from PIL import Image
from tqdm import tqdm

from model import ConcreteCrackCNN
from dataset import ConcreteDataset


CHECKPOINTS = Path("checkpoints")
METRICS = Path("results/metrics")
FIGURES = Path("results/figures")
PREDICTIONS = Path("results/predictions")

for folder in [METRICS, FIGURES, PREDICTIONS]:
    folder.mkdir(parents=True, exist_ok=True)


def evaluate_model(name, device, loader):

    print("\nEvaluating:", name)

    checkpoint = torch.load(
        CHECKPOINTS / f"{name}_best.pt",
        map_location=device
    )

    config = checkpoint["config"]

    model = ConcreteCrackCNN(
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    all_labels = []
    all_probabilities = []

    start = time.time()

    with torch.inference_mode():

        for images, labels in tqdm(
            loader,
            desc=f"Testing {name}"
        ):

            images = images.to(
                device,
                non_blocking=True
            )

            logits = model(images)

            probabilities = torch.sigmoid(
                logits.float()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    elapsed = time.time() - start

    y_true = np.array(all_labels).astype(int)

    y_prob = np.array(all_probabilities)

    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results = {

        "experiment": name,

        "best_epoch": checkpoint["epoch"],

        "learning_rate": config["lr"],

        "batch_size": config["batch_size"],

        "dropout": config["dropout"],

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true, y_prob
        ),

        "specificity": tn / (tn + fp),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "true_positive": int(tp),

        "test_images": len(y_true),

        "evaluation_seconds": elapsed
    }

    print("\nTEST RESULTS")

    for key, value in results.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Negative",
                "Positive"
            ],
            digits=4,
            zero_division=0
        )
    )

    # Save individual test predictions

    prediction_df = loader.dataset.data.copy()

    prediction_df["true_label"] = y_true
    prediction_df["predicted_label"] = y_pred
    prediction_df["crack_probability"] = y_prob

    prediction_df["correct"] = (
        y_true == y_pred
    )

    prediction_df.to_csv(
        PREDICTIONS /
        f"{name}_test_predictions.csv",
        index=False
    )

    # Confusion matrix

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix: {name}")

    plt.tight_layout()

    plt.savefig(
        FIGURES /
        f"{name}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # ROC curve

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"AUC = {results['roc_auc']:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve: {name}")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}_roc_curve.png",
        dpi=200
    )

    plt.close()

    # Precision-recall curve

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            y_prob
        )
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        recall,
        precision,
        linewidth=2
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title(
        f"Precision-Recall Curve: {name}"
    )

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        FIGURES /
        f"{name}_precision_recall.png",
        dpi=200
    )

    plt.close()

    # Misclassification analysis

    false_positives = prediction_df[
        (prediction_df["true_label"] == 0) &
        (prediction_df["predicted_label"] == 1)
    ]

    false_negatives = prediction_df[
        (prediction_df["true_label"] == 1) &
        (prediction_df["predicted_label"] == 0)
    ]

    fig, axes = plt.subplots(
        2, 5,
        figsize=(15, 7)
    )

    error_groups = [
        ("False Positive", false_positives),
        ("False Negative", false_negatives)
    ]

    for row, (title, errors) in enumerate(
        error_groups
    ):

        for ax in axes[row]:
            ax.axis("off")

        samples = errors.head(5)

        for col, (_, item) in enumerate(
            samples.iterrows()
        ):

            with Image.open(
                item["original_path"]
            ) as image:

                axes[row, col].imshow(
                    image.convert("RGB")
                )

            probability = item[
                "crack_probability"
            ]

            axes[row, col].set_title(
                f"{title}\nP(crack)={probability:.3f}",
                fontsize=10
            )

        if errors.empty:

            axes[row, 2].text(
                0.5,
                0.5,
                f"No {title}s",
                ha="center",
                va="center"
            )

    plt.suptitle(
        f"Misclassified Images: {name}"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES /
        f"{name}_misclassifications.png",
        dpi=200
    )

    plt.close()

    return results


def main():

    sns.set_theme(style="whitegrid")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("CONCRETE CRACK CNN FINAL EVALUATION")
    print("=" * 60)

    # Collect validation results

    summary_files = sorted(
        METRICS.glob("*_summary.csv")
    )

    summaries = []

    for file in summary_files:

        df = pd.read_csv(file)

        if "val_f1" in df.columns:
            summaries.append(df)

    if not summaries:

        raise RuntimeError(
            "No training summaries found."
        )

    comparison = pd.concat(
        summaries,
        ignore_index=True
    )

    comparison = comparison.sort_values(
        ["val_f1", "val_loss"],
        ascending=[False, True]
    ).reset_index(drop=True)

    comparison.to_csv(
        METRICS /
        "hyperparameter_comparison.csv",
        index=False
    )

    print("\nHYPERPARAMETER COMPARISON")

    columns = [
        "name",
        "lr",
        "batch_size",
        "dropout",
        "best_epoch",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_roc_auc"
    ]

    print(
        comparison[columns]
        .to_string(index=False)
    )

    best_name = str(
        comparison.iloc[0]["name"]
    )

    print("\nSelected best model:", best_name)

    # Hyperparameter comparison figure

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        comparison["name"],
        comparison["val_f1"] * 100
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    minimum = (
        comparison["val_f1"].min() * 100
    )

    plt.ylim(
        max(0, minimum - 1),
        100.5
    )

    plt.title(
        "Hyperparameter Tuning: Validation F1"
    )

    plt.ylabel("Validation F1 (%)")
    plt.xlabel("Experiment")
    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        FIGURES /
        "hyperparameter_comparison.png",
        dpi=200
    )

    plt.close()

    # Load the untouched test dataset

    test_dataset = ConcreteDataset(
        "data/splits/test.csv",
        training=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=device.type == "cuda"
    )

    print("\nTest images:", len(test_dataset))

    # Evaluate baseline and validation-selected model

    model_names = list(
        dict.fromkeys(
            ["baseline", best_name]
        )
    )

    results = []

    for name in model_names:

        if (
            CHECKPOINTS /
            f"{name}_best.pt"
        ).exists():

            result = evaluate_model(
                name,
                device,
                test_loader
            )

            results.append(result)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        METRICS /
        "final_test_results.csv",
        index=False
    )

    print("\nFINAL TEST PERFORMANCE")

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    print(
        results_df[
            ["experiment"] + metrics
        ].to_string(index=False)
    )

    # Test performance comparison

    plot_df = (
        results_df
        .set_index("experiment")[metrics]
        * 100
    )

    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 6)
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=8,
            padding=2
        )

    plt.title(
        "Final Held-Out Test Performance"
    )

    plt.ylabel("Score (%)")
    plt.xlabel("Model")
    plt.xticks(rotation=0)

    plt.ylim(
        max(0, plot_df.min().min() - 2),
        101
    )

    plt.legend(
        loc="lower right"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES /
        "final_test_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nEVALUATION COMPLETE")
    print("Selected model:", best_name)
    print("Results saved to:", METRICS)
    print("Figures saved to:", FIGURES)


if __name__ == "__main__":
    main()