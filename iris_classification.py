import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())
print("\nClass counts:\n", df["species"].value_counts())
print("\nSummary statistics:\n", df.drop(columns=["target"]).describe())

# Histograms of the 4 numeric features
iris.data.hist(figsize=(8, 6), bins=15, edgecolor="black")
plt.suptitle("Iris Feature Distributions")
plt.tight_layout()
plt.savefig("iris_histograms.png", dpi=150)
plt.close()

# Pairplot: scatter plots of every feature pair colored by species
sns.pairplot(df.drop(columns=["target"]), hue="species", diag_kind="hist")
plt.savefig("iris_pairplot.png", dpi=150)
plt.close()


from sklearn.model_selection import train_test_split

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=200, random_state=42)),
    ]),
    "K-Nearest Neighbors (k=5)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5)),
    ]),
    "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=iris.target_names, cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(f"cm_{filename}.png", dpi=150)
    plt.close()

# Predict on a new flower sample
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=iris.feature_names,
)
best_model = models["Logistic Regression"]
pred_idx = best_model.predict(new_flower)[0]
probs = best_model.predict_proba(new_flower)[0]

print("\nNew flower prediction:", iris.target_names[pred_idx])
for species, prob in zip(iris.target_names, probs):
    print(f"  {species}: {prob:.1%}")

from sklearn.tree import export_text

print("\nDecision Tree rules:")
print(export_text(models["Decision Tree"], feature_names=list(iris.feature_names)))
