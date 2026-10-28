"""Six classifiers on top of the pretrained face-embedding CNN (4 ML + 2 statistical)."""
import numpy as np
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# name -> (family, team member)   <- edit the member column to match your team
OWNERS = {
    "SVM (RBF)":                     ("ML", "Member A"),
    "Gaussian Naive Bayes":          ("Statistical", "Member A"),
    "kNN (k=3, cosine)":             ("ML", "Member B"),
    "Logistic Regression (softmax)": ("ML", "Member B"),
    "Random Forest":                 ("ML", "Member C"),
    "LDA (Fisherfaces-style)":       ("Statistical", "Member C"),
}


def make_models(seed=0):
    return {
        "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                         class_weight="balanced", random_state=seed),
        "Gaussian Naive Bayes": GaussianNB(),
        "kNN (k=3, cosine)": KNeighborsClassifier(n_neighbors=3, metric="cosine", weights="distance"),
        "Logistic Regression (softmax)": LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=seed, n_jobs=-1),
        "LDA (Fisherfaces-style)": LinearDiscriminantAnalysis(),
    }


class OpenSetModel:
    """Wraps a classifier trained with an 'Unknown' class.
    Output is 'Unknown' if the model says Unknown OR its confidence is below tau."""
    def __init__(self, clf, tau=0.5):
        self.clf, self.tau = clf, tau

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def predict(self, X, tau=None):
        tau = self.tau if tau is None else tau
        P = self.clf.predict_proba(X)
        j = P.argmax(1)
        labels = self.clf.classes_[j].astype(object)
        labels[(P.max(1) < tau) | (labels == "Unknown")] = "Unknown"
        return labels
