# Iris Flower Classification

A beginner-friendly machine learning project that classifies iris flowers into three species (**Setosa**, **Versicolor**, and **Virginica**) from petal and sepal measurements using `scikit-learn`.

## Dataset
- **Source:** Classic Iris dataset loaded via `sklearn.datasets.load_iris`
- **Samples:** 150 flowers (50 per species)
- **Features (cm):** `sepal length (cm)`, `sepal width (cm)`, `petal length (cm)`, `petal width (cm)`

## Workflow
1. **Exploratory Data Analysis (EDA):** Inspects dataset shape, missing values, class balance, summary statistics, feature histograms (`iris_histograms.png`), and feature pairplots (`iris_pairplot.png`).
2. **Train/Test Split:** Stratified 80/20 split (`120` training samples, `30` test samples) with `random_state=42`.
3. **Preprocessing & Training:** Scales features with `StandardScaler` inside `Pipeline` (preventing data leakage) and trains three classifiers:
   - Logistic Regression
   - K-Nearest Neighbors (`k=5`)
   - Decision Tree (`max_depth=3`)
4. **Evaluation:** Computes accuracy, precision/recall/F1 reports, and confusion matrix plots (`cm_*.png`).
5. **Inference & Interpretability:** Predicts species probabilities on a sample flower and prints the learned Decision Tree rules.

## Results (Test Set — 30 Samples)

| Model | Accuracy |
|---|---|
| Logistic Regression | 93.33% |
| K-Nearest Neighbors (`k=5`) | 93.33% |
| Decision Tree (`max_depth=3`) | 96.67% |

### Visuals
![Iris Pairplot](iris_pairplot.png)
![Decision Tree Confusion Matrix](cm_decision_tree.png)

## Setup & Usage

1. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the script:
   ```bash
   python iris_classification.py
   ```
