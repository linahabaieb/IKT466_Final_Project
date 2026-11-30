# IKT466 Final Project – Bird species from spectrograms

Group 67: Aristidis Akritidis, Sara Byklum and Lina Habaieb.

We classify bird species from spectrogram images of their sounds. A ResNet built from scratch in PyTorch is used as the base model, and we compare three classifiers on top of it: the ResNet's own linear layer, a multilayer perceptron (MLP) and a linear support vector machine (SVM).

## Dataset

[Bird Species Audio Spectrograms (CUB-200 Aligned)](https://www.kaggle.com/datasets/gevorgalaverdyan/bird-species-audio-spectrograms-cub-200-aligned)

Download the dataset and place the species folders in a folder called `spectrograms/` in the project root:

```
spectrograms/
    001.Black_footed_Albatross/
    002.Laysan_Albatross/
    ...
```

The dataset is not included in the repository.

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install grad-cam scikit-learn tqdm
```

The last line is only needed on branches where `requirements.txt` does not include these packages yet.

## Branches

| Branch | Content |
|---|---|
| `ResNet` | `ResNet.py` (ResNet34) and `resnet50.py` (ResNet50), trained with their own linear layer |
| `MLP` | `mlp.py`: ResNet34 with an MLP as the final layer |
| `svm` | `ResNetWithSvm.py`: ResNet34 with a linear SVM as the final layer |

## Running

All scripts use the same data split (70% training, 20% model selection, 10% final evaluation, `random_state=42`).

| Argument | Meaning |
|---|---|
| `--top_20` | Use only the 20 species with the most images. Without it, all species with more than 10 images (192) are used. |
| `--skip` | Add the extra skip connection from the input to the end of the ResNet. |

### ResNet

```
python ResNet.py --train --top_20 --skip
```

Without `--train`, the script evaluates the newest saved model.

In order to use the saved states, replace the value of the "best_state" variable in any of the ResNet.py or resnet50.py files. Alternatively, running the model from scratch will generate a state file for the model to use. That does require retraining the model.

### MLP

```
python mlp.py --top_20 --skip
```

Trains the ResNet34 and the MLP together from the start (20 epochs, SGD, learning rate 0.01, momentum 0.9) and keeps the epoch with the lowest model-selection loss. `mlp.py` uses `ResNet.py` from the `ResNet` branch. Results are saved in `results/mlp/top20/` or `results/mlp/all/`:

- `mlp_top20.log` / `mlp_all.log`: loss per epoch and final accuracy, precision, recall and F1
- `confusion_matrix.png`, `loss_plot.png` and `grad_cam.png`

### SVM

See the `svm` branch.

## Split, seeds and checkpoints

- **Split:** stratified by species, 70% training, 20% model selection, 10% final evaluation, `random_state=42`. Classes are filtered before splitting: all species with more than 10 images (192), or the 20 species with the most images. No other changes were made to the dataset.
- **Seeds:** only the data split uses a fixed seed. Model weights and batch order are not seeded, so retraining gives slightly different numbers.
- **Checkpoints:** the trained models are not in the repository because of their size. They can be recreated with the commands above. Each run saves the best model (`model34_*` for the ResNet, `results/mlp/*/resnet34_mlp.pt` for the MLP).
- **Metrics and figures:** the logs in `results/` contain the loss per epoch and the final accuracy, precision, recall and F1.

## Results

Final evaluation set, ResNet34 with the extra skip connection:

| Classifier | Top 20 accuracy | Top 20 F1 | All data accuracy | All data F1 |
|---|---|---|---|---|
| Linear layer | 85.54% | 85.30% | 60.18% | 56.24% |
| SVM | 81.93% | 81.14% | 30.78% | 23.72% |
| MLP | 72.89% | 68.73% | 40.04% | 35.15% |

Each model was trained once without a fixed random seed, so the results can vary between runs.
