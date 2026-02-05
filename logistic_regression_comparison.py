import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression

# -----------------------------
# Dataset Generation
# -----------------------------
X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=10,
    n_redundant=0,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Sigmoid Function
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# -----------------------------
# Logistic Regression From Scratch
# -----------------------------
class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None

    def compute_loss(self, y, y_pred):
        epsilon = 1e-9
        return -np.mean(
            y * np.log(y_pred + epsilon) +
            (1 - y) * np.log(1 - y_pred + epsilon)
        )

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = sigmoid(linear_model)

            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        final_pred = sigmoid(np.dot(X, self.weights) + self.bias)
        return self.compute_loss(y, final_pred)

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_pred = sigmoid(linear_model)
        return (y_pred >= 0.5).astype(int)

# -----------------------------
# Train Custom Model
# -----------------------------
custom_model = LogisticRegressionScratch(learning_rate=0.01, iterations=1000)
final_training_loss = custom_model.fit(X_train, y_train)

custom_predictions = custom_model.predict(X_test)

# -----------------------------
# Train Scikit-learn Model
# -----------------------------
sk_model = LogisticRegression(max_iter=1000)
sk_model.fit(X_train, y_train)
sk_predictions = sk_model.predict(X_test)

# -----------------------------
# Evaluation Metrics
# -----------------------------
custom_accuracy = accuracy_score(y_test, custom_predictions)
custom_precision = precision_score(y_test, custom_predictions)
custom_recall = recall_score(y_test, custom_predictions)

sk_accuracy = accuracy_score(y_test, sk_predictions)
sk_precision = precision_score(y_test, sk_predictions)
sk_recall = recall_score(y_test, sk_predictions)

print("Final Training Loss (Custom Model):", final_training_loss)

print("\nCustom Logistic Regression Metrics")
print("Accuracy:", custom_accuracy)
print("Precision:", custom_precision)
print("Recall:", custom_recall)

print("\nScikit-learn Logistic Regression Metrics")
print("Accuracy:", sk_accuracy)
print("Precision:", sk_precision)
print("Recall:", sk_recall)
