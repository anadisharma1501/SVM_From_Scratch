## Support Vector Machine (SVM) – From Scratch in NumPy

This project implements a **binary linear Support Vector Machine (SVM)** classifier from scratch using **NumPy**, and provides simple visualization utilities using **Matplotlib**. The synthetic dataset and train/test split are created with **scikit-learn**, but the SVM itself (training, prediction, decision function) is written by hand in `main.py`.

The main entrypoint is `train.py`, which:
- generates a 2D binary classification dataset
- trains the custom `SVM` model
- evaluates classification accuracy
- visualizes the decision boundary and (approximate) support vectors

---

## Installation

1. **Create and activate a virtual environment** (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate  # on Windows
# source .venv/bin/activate  # on macOS / Linux
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

---

## How to Run

From the project root (`SVM` directory), run:

```bash
python train.py
```

This will:

- print the SVM classification accuracy on the test split
- open a Matplotlib window showing:
  - the 2D training points, colored by class
  - the SVM decision boundary
  - the approximate support vectors highlighted

---

## Project Structure

- `main.py`  
  Contains the `SVM` class (fit, predict, decision function) and `visualize_svm` helper for plotting the decision boundary and support vectors.

- `train.py`  
  Builds a synthetic dataset with `sklearn.datasets.make_blobs`, performs a train/test split, trains the custom SVM, computes accuracy, and calls `visualize_svm`.

- `requirements.txt`  
  Python dependencies for the project.

---

## How This SVM Works (Intuition + Math)

### 1. What the model learns

- You have points \(x \in \mathbb{R}^d\) with labels \(y \in \{-1, +1\}\).
- The SVM learns a **line (in 2D)** or **hyperplane (in higher dimensions)**:
  - decision function: \(f(x) = w^\top x - b\)
  - prediction: \(\hat{y} = \text{sign}(f(x))\)

If \(f(x) > 0\) the point is on the \(+1\) side of the hyperplane, and if \(f(x) < 0\) it is on the \(-1\) side. The set of points with \(f(x) = 0\) is the decision boundary.

---

### 2. Margin: separating the classes with a “gap”

Instead of any line that separates the classes, SVM looks for a line that leaves the **largest possible gap (margin)** between the two classes.

- For each point, SVM looks at the quantity \(y \cdot f(x)\).
  - If this value is **large and positive**, the point is confidently on the correct side.
  - If it is **close to 1**, the point is close to the margin.
  - If it is **less than 1**, the point is inside the margin or misclassified.
- Maximizing the margin makes the classifier more robust to noise: small changes in the data are less likely to flip the prediction.

In the classical (hard-margin) case, SVM chooses \(w, b\) so that:

- all points are on the correct side with at least margin 1  
- the length of \(w\) is as small as possible (which corresponds to a large margin).

---

### 3. Soft margin and hinge loss

Real datasets usually **cannot be perfectly separated** by a line. Soft-margin SVM allows:

- some points to be **inside the margin**, and
- some points to be **misclassified**,

but penalizes these situations.

This penalty is measured with the **hinge loss**:

- For a point \((x, y)\) the hinge loss is  
  \(L_{\text{hinge}} = \max(0,\ 1 - y \cdot f(x))\).
- If the point is correctly classified and well outside the margin (\(y \cdot f(x) \ge 1\)), the loss is 0.
- If it is on the wrong side or too close to the boundary (\(y \cdot f(x) < 1\)), the loss is positive and grows as the point moves further to the wrong side.

The total objective combines:

- a **regularization term** that keeps \(\|w\|\) small (large margin),
- the **sum of hinge losses** over all points (classification errors / margin violations).

Your `lambda_param` controls the strength of the regularization: higher values push more strongly towards a simpler (larger-margin) separator.

---

### 4. What the training loop is doing

In `main.py`, training runs for `n_iters` passes over the data. For each sample:

1. It computes the margin value \(y \cdot f(x)\).
2. It checks the condition \(y \cdot f(x) \ge 1\):
   - **Condition holds** (correct side, outside the margin):  
     - only the regularization gradient is applied (shrinks \(w\) slightly).
   - **Condition fails** (inside the margin or misclassified):  
     - regularization gradient **plus** a correction term are applied, nudging \(w\) and \(b\) to reduce the hinge loss for that sample.

This is a simple form of **stochastic subgradient descent** on the soft-margin SVM objective.

---

### 5. Prediction and visualization

After training:

- The **decision function** evaluates \(f(X) = Xw - b\) for all samples.
- The **predicted labels** are \(\hat{y} = \text{sign}(f(X))\).

The `visualize_svm` helper:

- plots the 2D training points
- draws the decision boundary \(f(x) = 0\)
- draws two margin lines \(f(x) = \pm 1\)
- highlights points with \(y \cdot f(x) \approx 1\), which correspond to **approximate support vectors** (points that lie on or near the margin and “support” the separating hyperplane).

---

## Extending the Project

Here are some ideas to extend this implementation:

- **Tune hyperparameters**: experiment with `learning_rate`, `lambda_param`, and `n_iters`.
- **Try different datasets**: use `sklearn.datasets.make_circles`, `make_classification`, or real datasets.
- **Non-linear SVM**: map inputs into a higher-dimensional feature space (e.g., polynomial features) to approximate kernel methods.
- **Multiclass**: implement one-vs-rest or one-vs-one schemes on top of this binary SVM.

This project is a good starting point to understand **how SVMs work under the hood** before using the higher-level `sklearn.svm.SVC` implementation.

