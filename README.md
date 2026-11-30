# IKT466 Final Project – Bird species from spectrograms (Group 67)

Aristidis Akritidis, Sara Byklum and Lina Habaieb – University of Agder, 2026

We classify bird species from images of spectrograms of their sounds. A ResNet built from scratch in PyTorch (34 and 50 layers) is used as the feature extractor, and we compare three classifier heads on top of it:

- the ResNet's own linear (fully connected) layer
- a multilayer perceptron (MLP)
- a linear multiclass SVM

**Research question:** How much do different classifiers affect a Residual Network when trying to recognise birds based on the spectrograms of their sounds?

## Results (ResNet34 with extra skip connection, final evaluation set)

| Classifier | Top 20 accuracy | Top 20 F1 | All data accuracy | All data F1 |
|---|---|---|---|---|
| Linear layer | 85.54 % | 85.30 % | 60.18 % | 56.24 % |
| SVM | 81.93 % | 81.14 % | 30.78 % | 23.72 % |
| MLP | 72.89 % | 68.73 % | 40.04 % | 35.15 % |

See the report for details, confusion matrices and Grad-CAM.

## Dataset

**Bird Species Audio Spectrograms (CUB-200 Aligned)** (LINK HERE) – 9 270 spectrogram images (224 × 224) of 199 bird species.

The dataset is **not** included in the repository. Download it and place it so that each species has its own folder:

```
IKT466_Final_Project/
└── spectrograms/
    ├── 001.Black_footed_Albatross/
    ├── 002.Laysan_Albatross/
    └── ...
```

Two class settings are used:

- **All data:** every species with more than 10 images (192 species)
- **Top 20 (`--top_20`):** the 20 species with the most images

The data is split 70 % training / 20 % model selection / 10 % final evaluation, stratified by species, with `random_state=42`.

## Installation

Python 3.11+ is recommended. A GPU (CUDA) is used automatically if available.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install grad-cam scikit-learn tqdm
```

## Files

| File | What it does |
|---|---|
| `ResNet.py` | ResNet34 built from scratch, with its own linear output layer. Loads and splits the data. |
| `resnet50.py` | ResNet50 (bottleneck blocks), same setup as `ResNet.py`. |
| `mlp.py` | ResNet34 with the MLP (512 → 128 → classes, ReLU) as output layer, trained end-to-end. |
| `ResNetWithSvm.py` | ResNet34 with a linear multiclass SVM (hinge loss) as output layer. *(on the `svm` branch)* |
| `SVM.py`, `main.py`, `PreTrainedResNet.py` | Earlier experiments with an SVM on features from a pre-trained ResNet. |
| `results/` | Logs and figures from our runs. |

## How to run

All scripts use the same flags:

- `--top_20` – train and evaluate on the 20 species with the most images (default: all species with > 10 images)
- `--skip` – add the extra skip connection from the input to the end of the network

**ResNet34 / ResNet50 with linear layer**

```bash
python ResNet.py --train --top_20 --skip     # train ResNet34
python ResNet.py --top_20 --skip             # evaluate the latest saved ResNet34 model
python resnet50.py --train --top_20 --skip   # train ResNet50
```

Training: SGD (momentum 0.9), cross-entropy, 20 epochs, batch size 64, learning rate 0.01 (ResNet34) and 0.001 (ResNet50). The weights from the epoch with the lowest model-selection loss are saved as `model34_...` / `model50_...`. The confusion matrix, Grad-CAM and loss plot are saved as `.png` files in the project folder.

**ResNet34 + MLP**

```bash
python mlp.py --top_20 --skip    # top 20 species
python mlp.py --skip             # all species
```

Same training setup as ResNet34. Logs, the confusion matrix, Grad-CAM and loss plot are saved in `results/mlp/top20/` or `results/mlp/all/`.

**ResNet34 + SVM**

```bash
python ResNetWithSvm.py --train --train_top_20   # top 20 species
python ResNetWithSvm.py --train                  # all species
```

Multiclass hinge loss with an L2 penalty on the SVM weights and weight decay on the ResNet.

## Known limitations

- Some recordings are split into several spectrogram segments, and the data is split per image and not per recording. Segments from the same recording can therefore end up in both the training and the evaluation set, so the scores may be somewhat optimistic.
- Each model was trained only once.
