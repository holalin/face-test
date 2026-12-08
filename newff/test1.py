import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load extracted DINOv3 CLS features
X_train = np.load("features_train.npy")
y_train = np.load("labels_train.npy")

# 2. Train multinomial logistic regression classifier
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

train_acc = accuracy_score(y_train, clf.predict(X_train))
print(f"Train Accuracy: {train_acc:.4f}")

# 3. Evaluate on test set if available
if os.path.exists("features_test.npy") and os.path.exists("labels_test.npy"):
    X_test = np.load("features_test.npy")
    y_test = np.load("labels_test.npy")
    y_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(classification_report(y_test, y_pred, digits=3))

# 4. Save trained classifier
joblib.dump(clf, "emotion_classifier.pkl")
print("Saved classifier to emotion_classifier.pkl")
