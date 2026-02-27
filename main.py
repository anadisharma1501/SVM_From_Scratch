import numpy as np
import matplotlib.pyplot as plt

class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None
    
    def fit(self, X, y):
        n_samples, n_features = X.shape

        y_ = np.where(y <= 0, -1, 1)

        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for index, x_i in enumerate(X):
                condition = y_[index] * (np.dot(x_i, self.w) - self.b) >= 1

                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(x_i, y_[index]))
                    self.b -= self.lr * y_[index]


    def predict(self, X):
        approx = np.dot(X, self.w) - self.b

        return np.sign(approx)

    def decision_function(self, X):
        return np.dot(X, self.w) - self.b


def visualize_svm(model, X, y, title="SVM decision boundary", ax=None, show=True):
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(f"visualize_svm expects X with shape (n_samples, 2). Got {X.shape}.")

    if model.w is None or model.b is None:
        raise ValueError("Model appears unfitted (w/b are not set). Call fit() first.")

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    colors = np.where(y <= 0, "#d62728", "#1f77b4")
    ax.scatter(X[:, 0], X[:, 1], c=colors, s=40, alpha=0.9)

    pad = 0.8
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.decision_function(grid).reshape(xx.shape)

    ax.contourf(xx, yy, np.sign(zz), alpha=0.12, levels=[-1, 0, 1], colors=["#d62728", "#1f77b4"])
    cs = ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=1.4)
    ax.clabel(cs, inline=True, fontsize=9, fmt={-1: "-1 margin", 0: "boundary", 1: "+1 margin"})

    margins = y * model.decision_function(X)
    tol = 1e-2
    sv_mask = np.abs(margins - 1.0) <= tol
    if np.any(sv_mask):
        ax.scatter(
            X[sv_mask, 0],
            X[sv_mask, 1],
            s=120,
            facecolors="none",
            edgecolors="k",
            linewidths=1.6,
            label="support vectors (approx)",
        )
        ax.legend(loc="best")

    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    if show:
        plt.show()

    return ax
        
        