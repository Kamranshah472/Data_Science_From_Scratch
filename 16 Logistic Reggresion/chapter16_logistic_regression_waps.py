
import numpy as np
import matplotlib.pyplot as plt
import random
import math
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# ============================
# Figure 16-1 — Paid and Unpaid Users
# ============================
np.random.seed(0)
n = 200
experience = np.random.uniform(0, 15, n)
salary = np.random.uniform(30000, 120000, n)
paid_account = (experience * 0.5 + salary / 20000 + np.random.randn(n) * 0.5 > 8).astype(int)

plt.figure()
plt.scatter(experience[paid_account == 0], salary[paid_account == 0], label="Unpaid", alpha=0.7)
plt.scatter(experience[paid_account == 1], salary[paid_account == 1], label="Paid", alpha=0.7)
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Paid and Unpaid Users")
plt.legend()
plt.show()

# ============================
# Figure 16-2 — Linear Regression Predictions vs Actual
# ============================
X = np.column_stack((experience, salary))
y = paid_account
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lr = LinearRegression()
lr.fit(X_scaled, y)
predictions = lr.predict(X_scaled)

plt.figure()
plt.scatter(predictions, y)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Linear Regression Predictions vs Actual")
plt.show()

# ============================
# Figure 16-3 — Logistic Function
# ============================
def logistic(x):
    return 1 / (1 + math.exp(-x))

xs = np.linspace(-10, 10, 200)
ys = [logistic(x) for x in xs]

plt.figure()
plt.plot(xs, ys)
plt.xlabel("x")
plt.ylabel("logistic(x)")
plt.title("Logistic Function")
plt.grid(True)
plt.show()

# ============================
# Figure 16-4 — Logistic Regression Predicted vs Actual
# ============================
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.33, random_state=0)
logreg = LogisticRegression()
logreg.fit(X_train, y_train)

pred_probs = logreg.predict_proba(X_test)[:, 1]

plt.figure()
plt.scatter(pred_probs, y_test)
plt.xlabel("Predicted Probability")
plt.ylabel("Actual Outcome")
plt.title("Logistic Regression Predicted vs Actual")
plt.show()

# ============================
# Figure 16-5 — Decision Boundary (Logistic Regression)
# ============================
x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

Z = logreg.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure()
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, edgecolor='k', s=40)
plt.xlabel("Experience (scaled)")
plt.ylabel("Salary (scaled)")
plt.title("Decision Boundary (Logistic Regression)")
plt.show()

# ============================
# Figure 16-6 — SVM Separating Hyperplane
# ============================
svm = SVC(kernel="linear")
svm.fit(X_scaled, y)

Z = svm.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure()
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, edgecolor='k', s=40)
plt.xlabel("Experience (scaled)")
plt.ylabel("Salary (scaled)")
plt.title("SVM Separating Hyperplane")
plt.show()

# ============================
# Figure 16-7 — Nonseparable 1D Dataset
# ============================
np.random.seed(1)
X_1d = np.random.randn(20)
y_1d = np.array([1 if x > 0.5 else 0 for x in X_1d])

plt.figure()
plt.scatter(X_1d, y_1d, c=y_1d, cmap='bwr', edgecolor='k', s=80)
plt.xlabel("x")
plt.ylabel("Class")
plt.title("Nonseparable 1D Dataset")
plt.show()

# ============================
# Figure 16-8 — Separable in Higher Dimensions
# ============================
X_2d = np.column_stack((X_1d, X_1d**2))

svm_2d = SVC(kernel="linear")
svm_2d.fit(X_2d, y_1d)

xx2, yy2 = np.meshgrid(np.linspace(X_1d.min() - 1, X_1d.max() + 1, 200),
                       np.linspace((X_1d**2).min() - 1, (X_1d**2).max() + 1, 200))

Z2 = svm_2d.predict(np.c_[xx2.ravel(), yy2.ravel()])
Z2 = Z2.reshape(xx2.shape)

plt.figure()
plt.contourf(xx2, yy2, Z2, alpha=0.3)
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y_1d, cmap='bwr', edgecolor='k', s=80)
plt.xlabel("x")
plt.ylabel("x^2")
plt.title("Separable in Higher Dimensions")
plt.show()
