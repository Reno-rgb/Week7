"""So sánh k-NN và MLP trên cùng các mẫu Iris."""
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/iris.csv")
X = df[["dai_dai", "rong_dai", "dai_canh", "rong_canh"]]
y = df["nhan"]
names = df.sort_values("nhan")["ten_loai"].unique()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Pipeline học trung bình và độ lệch chuẩn riêng trên từng tập huấn luyện.
models = {
    "k-NN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0
    )),
    "Decision tree": DecisionTreeClassifier(max_depth=3, random_state=0),
}

print("Train:", len(X_train), "Test:", len(X_test))
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    correct = (pred == y_test).sum()
    print(f"\n{name}: {correct}/{len(y_test)} = {correct / len(y_test):.3f}")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=names, digits=3))

print("5-fold cross-validation (mean +/- std)")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"{name}: {scores.mean():.3f} +/- {scores.std():.3f}")
