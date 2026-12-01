# Premature Birth Prediction: KNN, SVM and Decision Tree

A supervised learning workshop aimed at helping gynecologists identify risk factors for premature birth and predict whether an expectant mother will need a premature delivery.

## Dataset

The `Accouchement.xls` file contains **390 patients** (already in premature labor) described by 13 prenatal variables, plus the target variable `PREMATURE` (`positif` / `negatif`).

**Class imbalance**: 266 `positif` vs. 124 `negatif`. The dataset is skewed, which should be taken into account when interpreting the metrics.

## Methodology

1. **Exploration**: `head`, `tail`, `shape`, class distribution (Seaborn `countplot`).
2. **Preparation**:
   - Target encoding with `pd.factorize` (`positif` = 0, `negatif` = 1).
   - Train/test split with `train_test_split(random_state=10)` (292 / 98 samples).
   - Normalization with `MinMaxScaler`, using the formula (x - xmin) / (xmax - xmin).
3. **Models tested**:
   - **KNN**: best `k` chosen via weighted F1 score for k from 1 to 39 (k = 39 selected).
   - **SVM** with 4 kernels: RBF, polynomial, linear, sigmoid.
   - **Decision tree**: full tree and a tree limited to `max_depth=4`.
4. **Evaluation**: confusion matrix, `classification_report`, and compared ROC curves and AUC.

## Results (test set, 98 samples)

| Model | Accuracy |
|-------|----------|
| KNN (k = 39) | 0.69 |
| SVM (RBF) | 0.65 |
| SVM (poly) | 0.71 |
| SVM (linear) | 0.66 |
| SVM (sigmoid) | 0.61 |
| Decision tree | 0.62 |

The polynomial-kernel SVM achieves the best accuracy, followed by KNN.

## Installation and usage

```bash
pip install -r requirements.txt
jupyter notebook Notebook_classification_Correction.ipynb
```

Place `Accouchement.xls` in the same folder as the notebook.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn.
