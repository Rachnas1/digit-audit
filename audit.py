"""Evaluate handwriting recognition under simulated sensor noise."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.dummy import DummyClassifier

def evaluate(y, predictions):
    matrix = confusion_matrix(y, predictions, labels=range(10))
    np.fill_diagonal(matrix, 0)
    actual, predicted = np.unravel_index(matrix.argmax(), matrix.shape)
    return accuracy_score(y, predictions), f"{actual} → {predicted} ({matrix[actual,predicted]})" if matrix.max() else "None"

if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    train_pixels, test_pixels, train_labels, test_labels = train_test_split(X / 16, y, stratify=y, random_state=42)
    model = LogisticRegression(max_iter=1000).fit(train_pixels, train_labels)
    baseline = DummyClassifier(strategy="most_frequent").fit(train_pixels, train_labels)
    noise = np.random.default_rng(42).normal(size=test_pixels.shape)
    print(f"Test samples: {len(test_labels)}. Majority baseline: {baseline.score(test_pixels,test_labels):.1%}\n")
    print("| Noise σ | Accuracy | Most frequent error (count) |\n|---|---|---|")
    for sigma in (0, .1, .2, .3, .4):
        noisy = np.clip(test_pixels + noise * sigma, 0, 1)
        score, error = evaluate(test_labels, model.predict(noisy))
        print(f"| {sigma} | {score:.1%} | {error} |")
