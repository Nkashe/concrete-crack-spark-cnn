import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from pyspark.sql import SparkSession
from sklearn.model_selection import train_test_split


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT = Path(r"D:\concrete-crack-spark-cnn")

DATA = ROOT / "concrete_images"
PROCESSED = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"
FIGURES = ROOT / "results/figures"
METRICS = ROOT / "results/metrics"

SEED = 42
IMAGE_SIZE = 128
SPARK_WORKERS = 8
SPARK_PARTITIONS = 32

for folder in [PROCESSED, SPLITS, FIGURES, METRICS]:
    folder.mkdir(parents=True, exist_ok=True)


# =====================================================
# SPARK PARALLEL IMAGE PROCESSING
# =====================================================

def process_partition(rows):

    from PIL import Image
    from pathlib import Path
    import numpy as np
    import hashlib

    for row in rows:

        path = Path(row)
        label = int(path.parent.name.lower() == "positive")

        try:

            with Image.open(path) as image:

                image = image.convert("RGB")

                width, height = image.size

                pixels = np.asarray(image)

                image_hash = hashlib.sha256(
                    pixels.tobytes()
                ).hexdigest()

                resized = image.resize(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    Image.Resampling.BILINEAR
                )

                destination = (
                    PROCESSED / path.parent.name / path.name
                )

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                resized.save(destination, quality=95)

                yield (
                    str(path),
                    str(destination),
                    label,
                    width,
                    height,
                    float(pixels.mean()),
                    float(pixels.std()),
                    path.stat().st_size,
                    image_hash,
                    True
                )

        except Exception as error:

            print(f"Image error: {path}: {error}")

            yield (
                str(path),
                "",
                label,
                0,
                0,
                0.0,
                0.0,
                0,
                "",
                False
            )


# =====================================================
# MAIN PIPELINE
# =====================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("CONCRETE CRACK DETECTION")
    print("PYSPARK EDA AND DATA PREPROCESSING")
    print("=" * 60)

    # -------------------------------------------------
    # 1. Discover images using Python
    # -------------------------------------------------

    print("\n[1/8] Discovering dataset images...")

    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA}"
        )

    image_paths = sorted(
        str(path)
        for path in DATA.rglob("*.jpg")
        if path.parent.name.lower() in ["positive", "negative"]
    )

    print(f"Found {len(image_paths):,} images")

    if not image_paths:
        raise RuntimeError("No images found in dataset")

    # -------------------------------------------------
    # 2. Initialize Spark
    # -------------------------------------------------

    print("\n[2/8] Initializing PySpark...")

    spark = (
        SparkSession.builder
        .appName("ConcreteCrackEDA")
        .master(f"local[{SPARK_WORKERS}]")
        .config("spark.driver.memory", "8g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    print("Spark version:", spark.version)
    print("Spark workers:", SPARK_WORKERS)
    print("RDD partitions:", SPARK_PARTITIONS)

    # -------------------------------------------------
    # 3. Parallel image processing
    # -------------------------------------------------

    print("\n[3/8] Processing images using Spark RDDs...")

    processing_start = time.time()

    try:

        records = (
            spark.sparkContext
            .parallelize(image_paths, SPARK_PARTITIONS)
            .mapPartitions(process_partition)
            .collect()
        )

    finally:

        spark.stop()

    processing_time = time.time() - processing_start

    print(
        f"Spark processing completed in "
        f"{processing_time:.2f} seconds"
    )

    columns = [
        "original_path",
        "path",
        "label",
        "width",
        "height",
        "mean_intensity",
        "std_intensity",
        "file_bytes",
        "hash",
        "valid"
    ]

    df = pd.DataFrame(records, columns=columns)

    df.to_csv(
        METRICS / "image_inventory.csv",
        index=False
    )

    # -------------------------------------------------
    # 4. Data quality and duplicate analysis
    # -------------------------------------------------

    print("\n[4/8] Checking data quality...")

    valid = df[df["valid"]].copy()

    corrupt = len(df) - len(valid)

    conflicts = (
        valid.groupby("hash")["label"]
        .nunique()
    )

    conflicting_hashes = conflicts[
        conflicts > 1
    ].index

    conflict_rows = int(
        valid["hash"].isin(conflicting_hashes).sum()
    )

    valid = valid[
        ~valid["hash"].isin(conflicting_hashes)
    ]

    duplicates = int(
        valid.duplicated("hash").sum()
    )

    clean = (
        valid.drop_duplicates("hash")
        .sort_values("original_path")
        .reset_index(drop=True)
    )

    if clean.empty:
        raise RuntimeError("No usable images remain")

    clean["class"] = clean["label"].map({
        0: "Negative",
        1: "Positive"
    })

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print("Total images:", len(df))
    print("Corrupt images:", corrupt)
    print("Conflicting hashes:", len(conflicting_hashes))
    print("Conflicting images removed:", conflict_rows)
    print("Duplicate images removed:", duplicates)
    print("Usable images:", len(clean))

    print("\nClass distribution:")
    print(clean["class"].value_counts())

    print("\nImage dimensions:")
    print(
        clean.groupby(["width", "height"])
        .size()
    )

    print("\nDescriptive statistics:")

    statistics = clean[
        [
            "width",
            "height",
            "mean_intensity",
            "std_intensity",
            "file_bytes"
        ]
    ].describe()

    print(statistics)

    statistics.to_csv(
        METRICS / "dataset_statistics.csv"
    )

    clean.to_csv(
        METRICS / "clean_dataset.csv",
        index=False
    )

    quality_summary = pd.DataFrame([{
        "total_images": len(df),
        "corrupt_images": corrupt,
        "conflicting_hashes": len(conflicting_hashes),
        "conflicting_images_removed": conflict_rows,
        "duplicates_removed": duplicates,
        "usable_images": len(clean),
        "negative_images": int(
            (clean["label"] == 0).sum()
        ),
        "positive_images": int(
            (clean["label"] == 1).sum()
        ),
        "spark_workers": SPARK_WORKERS,
        "spark_partitions": SPARK_PARTITIONS,
        "processing_seconds": processing_time
    }])

    quality_summary.to_csv(
        METRICS / "data_quality_summary.csv",
        index=False
    )

    # -------------------------------------------------
    # 5. Exploratory data analysis
    # -------------------------------------------------

    print("\n[5/8] Generating EDA figures...")

    sns.set_theme(style="whitegrid")

    palette = {
        "Negative": "#3498db",
        "Positive": "#e67e22"
    }

    # FIGURE 1: Class distribution

    plt.figure(figsize=(8, 5))

    counts = (
        clean["class"]
        .value_counts()
        .reindex(["Negative", "Positive"], fill_value=0)
    )

    bars = plt.bar(
        counts.index,
        counts.values,
        color=[
            palette["Negative"],
            palette["Positive"]
        ]
    )

    plt.bar_label(
        bars,
        labels=[f"{v:,}" for v in counts.values],
        padding=5
    )

    plt.ylim(0, counts.max() * 1.15)
    plt.title("Concrete Crack Dataset Class Distribution")
    plt.xlabel("Image Class")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "01_class_distribution.png",
        dpi=200
    )

    plt.close()

    print("Saved 01_class_distribution.png")

    # FIGURE 2: Sample images

    fig, axes = plt.subplots(
        2, 5,
        figsize=(14, 6)
    )

    for row, label in enumerate([0, 1]):

        subset = clean[clean["label"] == label]

        samples = subset.sample(
            min(5, len(subset)),
            random_state=SEED
        )

        for ax in axes[row]:
            ax.axis("off")

        for col, (_, sample) in enumerate(
            samples.iterrows()
        ):

            with Image.open(
                sample["original_path"]
            ) as image:

                axes[row, col].imshow(
                    image.convert("RGB")
                )

            axes[row, col].set_title(
                sample["class"]
            )

    plt.suptitle(
        "Sample Concrete Surface Images",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "02_sample_images.png",
        dpi=200
    )

    plt.close()

    print("Saved 02_sample_images.png")

    # FIGURE 3: Mean pixel intensity

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=clean,
        x="mean_intensity",
        hue="class",
        palette=palette,
        bins=40,
        element="step"
    )

    plt.title("Mean Pixel Intensity by Class")
    plt.xlabel("Mean Pixel Intensity (0-255)")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "03_pixel_intensity.png",
        dpi=200
    )

    plt.close()

    print("Saved 03_pixel_intensity.png")

    # FIGURE 4: Image contrast

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=clean,
        x="class",
        y="std_intensity",
        hue="class",
        palette=palette,
        legend=False
    )

    plt.title("Pixel Intensity Variation by Class")
    plt.xlabel("Image Class")
    plt.ylabel("Pixel Standard Deviation")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "04_image_contrast.png",
        dpi=200
    )

    plt.close()

    print("Saved 04_image_contrast.png")

    # FIGURE 5: Image file sizes

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=clean.assign(
            file_kb=clean["file_bytes"] / 1024
        ),
        x="file_kb",
        hue="class",
        palette=palette,
        bins=40
    )

    plt.title("Image File Size Distribution")
    plt.xlabel("File Size (KB)")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "05_file_sizes.png",
        dpi=200
    )

    plt.close()

    print("Saved 05_file_sizes.png")

    # -------------------------------------------------
    # 6. Stratified data splitting
    # -------------------------------------------------

    print("\n[6/8] Splitting dataset...")

    train, remaining = train_test_split(
        clean,
        test_size=0.30,
        stratify=clean["label"],
        random_state=SEED
    )

    val, test = train_test_split(
        remaining,
        test_size=0.50,
        stratify=remaining["label"],
        random_state=SEED
    )

    # Verify no exact duplicate leakage

    assert not (
        set(train["hash"]) & set(val["hash"])
    )

    assert not (
        set(train["hash"]) & set(test["hash"])
    )

    assert not (
        set(val["hash"]) & set(test["hash"])
    )

    assert (
        len(train) + len(val) + len(test)
        == len(clean)
    )

    print("Exact duplicate leakage checks passed.")

    datasets = {
        "train": train,
        "val": val,
        "test": test
    }

    summary = []

    for name, subset in datasets.items():

        subset.to_csv(
            SPLITS / f"{name}.csv",
            index=False
        )

        summary.append({
            "split": name,
            "total": len(subset),
            "negative": int(
                (subset["label"] == 0).sum()
            ),
            "positive": int(
                (subset["label"] == 1).sum()
            ),
            "percentage": (
                len(subset) / len(clean)
            ) * 100
        })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        METRICS / "split_summary.csv",
        index=False
    )

    print("\nDATA SPLITTING SUMMARY")
    print(summary.to_string(index=False))

    # -------------------------------------------------
    # 7. Generate splitting visualization
    # -------------------------------------------------

    print("\n[7/8] Generating split visualization...")

    ax = summary.set_index("split")[
        ["negative", "positive"]
    ].plot(
        kind="bar",
        stacked=True,
        figsize=(9, 6),
        color=[
            palette["Negative"],
            palette["Positive"]
        ]
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            label_type="center",
            color="white",
            fontsize=10,
            fontweight="bold"
        )

    plt.title("Stratified Dataset Splitting")
    plt.ylabel("Number of Images")
    plt.xlabel("Dataset Split")
    plt.xticks(rotation=0)

    plt.legend(
        ["Negative", "Positive"]
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "06_data_splitting.png",
        dpi=200
    )

    plt.close()

    print("Saved 06_data_splitting.png")

    # -------------------------------------------------
    # 8. Final summary
    # -------------------------------------------------

    elapsed = time.time() - start_time

    print("\n[8/8] Pipeline completed!")

    print("\n" + "=" * 60)
    print("EDA AND PREPROCESSING COMPLETE")
    print("=" * 60)

    print(f"Total original images: {len(df):,}")
    print(f"Usable images: {len(clean):,}")
    print(f"Training images: {len(train):,}")
    print(f"Validation images: {len(val):,}")
    print(f"Testing images: {len(test):,}")

    print(
        f"Processed image size: "
        f"{IMAGE_SIZE} x {IMAGE_SIZE}"
    )

    print(f"Spark processing time: {processing_time:.2f}s")
    print(f"Total execution time: {elapsed:.2f}s")

    print("\nOUTPUT LOCATIONS")
    print("Processed images:", PROCESSED)
    print("EDA figures:", FIGURES)
    print("Dataset manifests:", SPLITS)
    print("Dataset statistics:", METRICS)

    print("\nREADY FOR CNN TRAINING")


if __name__ == "__main__":
    main()