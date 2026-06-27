import pandas as pd
import matplotlib.pyplot as plt

from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

df = pd.read_csv(r"C:\Users\anshu\Downloads\archive (4)\heart.csv")

print(df.info())
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.describe())

print(df["target"].value_counts())

df["target"].value_counts().plot(kind="bar")
plt.title("Disease Distribution")
plt.xlabel("Disease")
plt.ylabel("Count")
plt.show()

df.hist(figsize=(15, 10))
plt.tight_layout()
plt.show()

for column in df.columns[:-1]:
    plt.figure(figsize=(5, 3))
    plt.boxplot(df[column])
    plt.title(column)
    plt.show()

plt.figure(figsize=(6, 4))
plt.scatter(df["age"], df["target"])
plt.xlabel("Age")
plt.ylabel("Disease")
plt.title("Age vs Disease")
plt.show()

plt.figure(figsize=(6, 4))
plt.scatter(df["chol"], df["target"])
plt.xlabel("Cholesterol")
plt.ylabel("Disease")
plt.title("Cholesterol vs Disease")
plt.show()

print(df.groupby("target").mean())

print(df.isnull().sum())
print(df.duplicated().sum())

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = GaussianNB()
model.fit(X_train, y_train)

prediction = model.predict(X_test)
prediction_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, prediction)
precision = precision_score(y_test, prediction)
recall = recall_score(y_test, prediction)
f1 = f1_score(y_test, prediction)
cm = confusion_matrix(y_test, prediction)
roc_auc = roc_auc_score(y_test, prediction_prob)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print(cm)
