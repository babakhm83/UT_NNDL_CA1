# Neural Network Foundations: MLPs, Adaline, and Autoencoders

A four-part study of foundational neural network models, built as the first assignment for a Neural Networks and Deep Learning course. The assignment covers multi-layer perceptrons for binary classification and regression, a from-scratch implementation of the Adaline (Adaptive Linear Neuron) learning rule, and autoencoder-based unsupervised feature learning for downstream classification.

**Institution:** University of Tehran, School of Electrical and Computer Engineering
**Course:** Neural Networks and Deep Learning
**Author:** Babak Hosseini Mohtasham
**Assignment specification:** [`NNDL_HW1.pdf`](./NNDL_HW1.pdf) · **Written report (Persian):** [`CA1_report_fa.pdf`](./CA1_report_fa.pdf)

---

## Overview

The assignment is split into four independent notebooks, each addressing a distinct neural network model or design question:

| Notebook | Task |
|---|---|
| [`Q1/Q1.ipynb`](./Q1/Q1.ipynb) | Binary classification (credit card fraud detection) with MLPs, comparing single- vs. two-layer architectures, dropout, L2 regularization, and automated hyperparameter search |
| [`Q2/Q2.ipynb`](./Q2/Q2.ipynb) | Regression (concrete compressive strength prediction) with MLPs, comparing loss functions (MSE, MAE, Huber) and optimizers (SGD, Adam, RMSprop) |
| [`Q3/Q3.ipynb`](./Q3/Q3.ipynb) | Adaline (delta rule / Widrow-Hoff learning) implemented from scratch in NumPy, applied to binary classification on the Iris dataset, including its behavior on non-linearly separable classes |
| [`Q4/Q4.ipynb`](./Q4/Q4.ipynb) | Unsupervised representation learning with autoencoders on MNIST, using the frozen encoder as a feature extractor for a downstream digit classifier |

**Objectives:**

1. Design and train MLPs for both classification and regression tasks, and empirically compare the effect of network depth, regularization (dropout, L2), loss function choice, and optimizer choice on training dynamics and generalization.
2. Implement the Adaline learning rule from first principles — without any deep learning framework — and analyze how learning rate affects convergence and the resulting decision boundary, including on data that isn't linearly separable.
3. Train autoencoders of varying latent dimensionality and depth, evaluate reconstruction quality, and quantify how well a frozen, unsupervised encoder's representation supports a supervised classification task compared to training with labels from the start.

## Methodology

### Q1 — Fraud Detection MLP
Trained on the Kaggle Credit Card Fraud dataset (`creditcard.csv`, ~285K transactions, ~0.17% positive class) using `TensorFlow`/`Keras`. Four single-layer architectures (baseline, dropout, L2 regularization, both combined) and a two-layer architecture were trained and compared, followed by an `Optuna`-based random search over hidden units, regularization strength, dropout rate, and batch size. A logistic regression baseline and a standardization-vs-normalization ablation were also evaluated.

### Q2 — Concrete Strength MLP
Trained on the Concrete Compressive Strength dataset (`ConcreteStrengthData.csv`) using `TensorFlow`/`Keras`. Compared 16- vs. 32-unit hidden layers, training with a reduced vs. full feature set (after correlation-based feature selection dropped `FlyAshComponent` and `WaterComponent`), the effect of epoch count on over/underfitting, three loss functions (MSE, MAE, Huber), and three optimizers (SGD, Adam, RMSprop).

### Q3 — Adaline from Scratch
The full Adaline training loop (weighted sum, delta-rule weight update, per-epoch loss/accuracy tracking) is implemented directly with NumPy — no `scikit-learn` estimator or deep learning framework is used for the model itself. Trained on two Iris feature subsets: petal length/width for setosa-vs-versicolor (linearly separable) and for versicolor-vs-virginica (not linearly separable), across three learning rates (0.02, 0.005, 0.001), to study convergence speed and the limits of a linear model on non-separable data.

### Q4 — Autoencoders on MNIST
Built three symmetric fully-connected autoencoders of increasing depth and varying latent size (8, 4, and 32 dimensions, the last with an extra hidden layer) on flattened, normalized MNIST digits using `TensorFlow`/`Keras`, trained to minimize reconstruction MSE. Each encoder was then frozen and used as a fixed feature extractor beneath a small trainable classification head, to measure how much label-free pretraining alone can support supervised digit classification.

## Repository Structure

| Path | Description |
|---|---|
| [`Q1/Q1.ipynb`](./Q1/Q1.ipynb) | Fraud detection MLP: EDA, preprocessing, model variants, hyperparameter search, and evaluation |
| [`Q2/Q2.ipynb`](./Q2/Q2.ipynb) | Concrete strength regression MLP: EDA, feature selection, architecture/loss/optimizer comparisons |
| [`Q2/ConcreteStrengthData.csv`](./Q2/ConcreteStrengthData.csv) | Concrete Compressive Strength dataset used in Q2 |
| [`Q3/Q3.ipynb`](./Q3/Q3.ipynb) | From-scratch Adaline implementation, decision boundary and convergence analysis on Iris |
| [`Q4/Q4.ipynb`](./Q4/Q4.ipynb) | Autoencoder architectures, reconstruction evaluation, and encoder-based MNIST classification |
| [`NNDL_HW1.pdf`](./NNDL_HW1.pdf) | Original assignment specification |
| [`CA1_report_fa.pdf`](./CA1_report_fa.pdf) | Written report (Persian) accompanying the notebooks |

> **Note on data:** the Q1 and Q4 datasets (Kaggle Credit Card Fraud, and MNIST) are downloaded/loaded directly within their notebooks (via the Kaggle API and `tensorflow.keras.datasets`, respectively) rather than committed to the repository; Q2's dataset and Q3's (`scikit-learn`'s built-in Iris) are either included or loaded automatically.

## Key Results

**Fraud detection reached 99.9% overall accuracy**, but — as expected on a dataset with roughly 1 fraudulent transaction per 600 — accuracy alone is a misleading headline metric. Precision and recall told a more complete story: the best-performing variant (a plain single-layer MLP, no dropout or regularization) reached **0.999 accuracy with 0.894 precision and 0.682 recall** (F1 = 0.774), while adding dropout and/or L2 regularization traded some recall away for negligible accuracy change (recall fell as low as 0.419 for the most regularized variant) — a reminder that regularization tuned without attention to class imbalance can quietly hurt the metric that matters most for a fraud detector.

**For concrete strength regression, Adam consistently outperformed SGD and RMSprop** in both convergence speed and final validation loss under a Huber loss, and dropping two weakly-correlated features (`FlyAshComponent`, `WaterComponent`) had minimal impact on final MSE/MAE — indicating the model wasn't relying heavily on them.

**Adaline converged reliably on linearly separable classes but never below the Bayes error on the non-separable pair**, as expected for a linear model: on setosa-vs-versicolor, all three learning rates converged to near-perfect train/test accuracy within 10 epochs, while on versicolor-vs-virginica (not linearly separable in petal length/width), loss plateaued and accuracy stayed capped by the classes' inherent overlap regardless of learning rate or additional epochs — a clean empirical illustration of the linear model's expressiveness ceiling.

**A frozen autoencoder's latent representation supported meaningfully accurate MNIST classification without ever seeing labels during pretraining**, and representation quality scaled clearly with latent capacity: encoders with 4, 8, and 32 latent dimensions gave downstream classification accuracies of roughly 76%, 82%, and **93.9%** respectively — showing that a wider, deeper unsupervised bottleneck preserves substantially more class-discriminative structure, closing much (though not all) of the gap to a fully end-to-end supervised classifier.

*(Full training curves, decision boundary visualizations, model architecture diagrams, and written discussion of over/underfitting, regularization tradeoffs, and representation learning are in the notebooks and the accompanying report.)*

## Reproducing the Results

1. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn tensorflow optuna kaggle`.
2. **Q1:** requires a configured Kaggle API token (`kaggle.json`) to download the Credit Card Fraud dataset; the notebook handles the download and unzip automatically.
3. **Q2:** `ConcreteStrengthData.csv` is included in `Q2/`; run the notebook directly.
4. **Q3:** uses `scikit-learn`'s built-in Iris dataset; no external data needed.
5. **Q4:** uses `tensorflow.keras.datasets.mnist`, downloaded automatically on first run.
6. Each notebook can be run top-to-bottom independently; random seeds are fixed (`np.random.seed(42)`, `tf.random.set_seed(42)`) for reproducibility.

## Notes on Scope

- All deep learning models in this project (Q1, Q2, and Q4) are implemented with **TensorFlow/Keras**; Q3's Adaline is implemented with plain **NumPy**, with no deep learning framework involved. `scikit-learn` is used throughout for data splitting, scaling, the Iris/MNIST datasets, and evaluation metrics.
- The 99.9% figure for Q1 refers to overall accuracy on a heavily imbalanced dataset; precision/recall/F1 (reported alongside in the notebook) are the more informative metrics for this task and are discussed in the Key Results above.
- The 93.9% figure for Q4 refers to validation accuracy of the classifier built on the deepest, widest encoder (32-dimensional latent space with an additional hidden layer), representing the best-performing feature extractor of the three encoder architectures compared.
