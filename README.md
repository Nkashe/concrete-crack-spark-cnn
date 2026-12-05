
@'
# Spark-Based Deep Learning for Automatic Concrete Crack Detection Using CNNs

## Project Overview

This project integrates Apache Spark and PyTorch to automatically
classify concrete surface images as cracked or uncracked.

Apache Spark performs parallel image processing, data quality
inspection, exploratory data analysis and preprocessing.
A custom Convolutional Neural Network (CNN) performs
GPU-accelerated binary image classification.

## Team Members

- Sibonginkosi Trust Nkashe
- Beven Mpofu
- Memory Mhembere

Michigan Technological University | Fall 2026

## Project Objectives

- Automate concrete crack image classification.
- Implement parallel image processing using PySpark.
- Develop and train a custom CNN architecture.
- Investigate hyperparameter optimization.
- Evaluate model performance and classification errors.

## Dataset

Source: [Concrete Crack Images for Classification](https://data.mendeley.com/datasets/5y9wdsg2zt/2)

| Dataset characteristic | Value |
|---|---:|
| Original images | 40,000 |
| Original positive images | 20,000 |
| Original negative images | 20,000 |
| Exact duplicates removed | 1,598 |
| Corrupted images | 0 |
| Clean images | 38,402 |
| Original dimensions | 227 x 227 |
| Processed dimensions | 128 x 128 |

### Dataset Splitting

| Split | Negative | Positive | Total |
|---|---:|---:|---:|
| Training (70%) | 13,102 | 13,779 | 26,881 |
| Validation (15%) | 2,808 | 2,952 | 5,760 |
| Testing (15%) | 2,808 | 2,953 | 5,761 |

![Dataset Distribution](results/figures/01_class_distribution.png)

![Sample Images](results/figures/02_sample_images.png)

![Data Splitting](results/figures/06_data_splitting.png)

## System Architecture

```mermaid
flowchart TD
    A[Raw Concrete Images] --> B[PySpark Parallel Processing]
    B --> C[Image Validation and EDA]
    C --> D[Duplicate Removal and Resizing]
    D --> E[Stratified Dataset Splitting]
    E --> F[PyTorch Data Loaders]
    F --> G[GPU Accelerated CNN Training]
    G --> H[Hyperparameter Tuning]
    H --> I[Model Evaluation]
    I --> J[Crack Classification]
```

## Spark Processing

The Spark pipeline uses eight local worker slots and 32 RDD
partitions to process 40,000 concrete images.

Processing tasks include:

- Image validation
- Image dimension inspection
- Pixel intensity analysis
- Image contrast analysis
- SHA-256 duplicate detection
- Image resizing
- Dataset manifest generation

| Processing metric | Result |
|---|---:|
| Spark worker slots | 8 |
| RDD partitions | 32 |
| Spark processing time | 69.96 seconds |
| Total pipeline time | 78.66 seconds |

Python file discovery and Spark RDD processing were used to
avoid Windows native Hadoop filesystem compatibility issues.

## Exploratory Data Analysis

### Pixel Intensity Distribution

![Pixel Intensity](results/figures/03_pixel_intensity.png)

### Image Contrast

![Image Contrast](results/figures/04_image_contrast.png)

### File Size Distribution

![File Sizes](results/figures/05_file_sizes.png)

## Data Preprocessing

- RGB image conversion
- Resizing to 128 x 128 pixels
- Exact duplicate removal
- Stratified data splitting
- Pixel normalization to approximately [-1, 1]
- Random horizontal and vertical flips
- Random rotations of up to 10 degrees
- Brightness and contrast augmentation

Random augmentation is applied only to training images.

## CNN Architecture

The custom CNN contains three convolutional blocks followed
by global average pooling and fully connected layers.

```mermaid
flowchart TD
    A["Input: 3 x 128 x 128"] --> B["Conv Block 1: 32 x 64 x 64"]
    B --> C["Conv Block 2: 64 x 32 x 32"]
    C --> D["Conv Block 3: 128 x 16 x 16"]
    D --> E["Global Average Pooling: 128"]
    E --> F["Fully Connected: 64"]
    F --> G["Dropout: 0.50"]
    G --> H["Output: 1 Logit"]
    H --> I["Sigmoid: Crack Probability"]
```

Each convolutional block contains convolution, batch
normalization, ReLU activation and max pooling.

**Total trainable parameters: 102,017**

## Selected Hyperparameters

| Hyperparameter | Value |
|---|---|
| Input size | 128 x 128 x 3 |
| Convolutional filters | 32, 64, 128 |
| Kernel size | 3 x 3 |
| Optimizer | Adam |
| Loss function | BCEWithLogitsLoss |
| Learning rate | 0.001 |
| Batch size | 16 |
| Dropout | 0.50 |
| Weight decay | 0.0001 |
| Training epochs | 3 |
| Random seed | 42 |
| Classification threshold | 0.50 |
| Training precision | Mixed FP16 |

## Hyperparameter Tuning

Six configurations were evaluated using validation F1-score.

| Experiment | Learning Rate | Batch Size | Dropout | Validation F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.001 | 32 | 0.40 | 99.5929% |
| Learning rate tuning | 0.0003 | 32 | 0.40 | 99.5939% |
| Batch size tuning | 0.001 | 16 | 0.40 | 99.7795% |
| Combined tuning | 0.0003 | 16 | 0.40 | 99.7626% |
| Lower dropout | 0.001 | 16 | 0.30 | 99.7456% |
| Higher dropout | 0.001 | 16 | 0.50 | **99.7967%** |

The dropout05 configuration was selected based on the highest
validation F1-score.

![Hyperparameter Comparison](results/figures/hyperparameter_comparison.png)

## Training Performance

### Baseline CNN

![Baseline Learning Curves](results/figures/baseline_learning_curves.png)

### Optimized CNN

![Optimized Learning Curves](results/figures/dropout05_learning_curves.png)

## Final Test Results

Both models were evaluated on 5,761 test images.

| Metric | Baseline CNN | Optimized CNN |
|---|---:|---:|
| Accuracy | 99.5313% | 99.7223% |
| Precision | 99.6269% | 99.6618% |
| Recall | 99.4582% | 99.7968% |
| F1-score | 99.5425% | 99.7293% |
| ROC-AUC | 0.999758 | 0.999925 |
| Specificity | 99.6083% | 99.6439% |
| False positives | 11 | 10 |
| False negatives | 16 | 6 |
| Correct predictions | 5,734 | 5,745 |
| Total errors | 27 | 16 |

The optimized CNN reduced total classification errors by
40.74% and false negatives by 62.50% relative to the baseline.

![Final Performance](results/figures/final_test_comparison.png)

## Confusion Matrix

![Optimized Confusion Matrix](results/figures/dropout05_confusion_matrix.png)

## ROC Curve

![ROC Curve](results/figures/dropout05_roc_curve.png)

## Precision-Recall Curve

![Precision Recall](results/figures/dropout05_precision_recall.png)

## Misclassification Analysis

![Misclassified Images](results/figures/dropout05_misclassifications.png)

The optimized CNN incorrectly classified 16 of the 5,761 test
images, including 10 false positives and six false negatives.

## Hardware Configuration

Dell Precision 7960 Tower Workstation:

| Component | Specification |
|---|---|
| CPU | Intel Xeon w7-3565X |
| Physical CPU cores | 32 |
| RAM | Approximately 132 GB |
| GPU | NVIDIA RTX 5000 Ada Generation |
| GPU memory | 32 GB |
| CUDA runtime | 13.0 |

## Software and Technologies

- Python 3.14
- Apache Spark / PySpark 4.3.0
- PyTorch 2.14.1+cu130
- Torchvision 0.29.1+cu130
- Microsoft OpenJDK 17
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Visual Studio Code
- Git and GitHub

## Installation

Clone the repository:

```bash
git clone https://github.com/Nkashe/concrete-crack-spark-cnn.git
cd concrete-crack-spark-cnn
```

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn pillow tqdm pyspark
```

Install a compatible CUDA-enabled PyTorch build:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Install Java 17 and configure JAVA_HOME before running Spark.

## Reproducing the Experiments

Download the dataset from Mendeley Data and extract it into
the concrete_images directory.

Update the ROOT path in scripts/spark_eda.py to match your
local project directory.

Regenerate the dataset manifests because the original
manifests contain machine-specific absolute paths.

### Data Preparation

```bash
python scripts/spark_eda.py
```

### Baseline Training

```bash
python scripts/train.py --name baseline --epochs 3 --batch-size 32 --lr 0.001 --dropout 0.4 --workers 4
```

### Hyperparameter Tuning

```bash
python scripts/train.py --name lr_0003 --epochs 3 --batch-size 32 --lr 0.0003 --dropout 0.4 --workers 4

python scripts/train.py --name batch16 --epochs 3 --batch-size 16 --lr 0.001 --dropout 0.4 --workers 4

python scripts/train.py --name lr_0003_batch16 --epochs 3 --batch-size 16 --lr 0.0003 --dropout 0.4 --workers 4

python scripts/train.py --name dropout03 --epochs 3 --batch-size 16 --lr 0.001 --dropout 0.3 --workers 4

python scripts/train.py --name dropout05 --epochs 3 --batch-size 16 --lr 0.001 --dropout 0.5 --workers 4
```

### Final Evaluation

```bash
python scripts/evaluate.py
```

## Project Structure

```text
concrete-crack-spark-cnn/
├── scripts/
│   ├── spark_eda.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── data/
│   └── splits/
├── checkpoints/
├── notebooks/
├── presentation/
├── results/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
├── requirements.txt
├── .gitignore
└── README.md
```

Raw images, processed images, virtual environments and
temporary files are excluded from the repository.

## Research Limitations

- Different patches from the same source photograph may
  appear across dataset splits despite exact duplicate removal.
- All experiments used a single random seed.
- Training was limited to three epochs.
- The test set was evaluated twice during experimentation.
- Final model selection was based on validation F1-score.
- Independent field-image evaluation is required to establish
  real-world generalizability.
- The classifier is intended to support image screening,
  not replace professional structural inspections.

## Future Work

- Source-photograph-based dataset splitting.
- Evaluation using independent infrastructure images.
- Transfer learning with pretrained CNN architectures.
- Crack segmentation and localization.
- Multi-seed experimental comparisons.
- Distributed training and scalability benchmarking.
- Deployment as an automated inspection-support application.

## Conclusion

The project demonstrates the successful integration of
Apache Spark parallel data processing and GPU-accelerated
deep learning for concrete crack classification.

After evaluating six hyperparameter configurations, the
validation-selected CNN achieved 99.72% test accuracy and
99.73% test F1-score on the available patch-level test split.

## References

- Concrete Crack Images for Classification, Mendeley Data:
  https://data.mendeley.com/datasets/5y9wdsg2zt/2
- Apache Spark: https://spark.apache.org/
- PyTorch: https://pytorch.org/
- Scikit-learn: https://scikit-learn.org/

## Acknowledgments

Michigan Technological University.

'@ | Set-Content -Path README.md -Encoding utf8
