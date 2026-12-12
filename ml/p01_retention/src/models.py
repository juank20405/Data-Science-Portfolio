"""The models of the retention project, in one place, each with the family it belongs to.

Settings are deliberately plain: the tournament in the notebook compares families, and the tuning section then
tunes the finalist. Models that need a lot of time on 30,000 rows (kernel SVM) are trained on a stated subsample, with
class weights so that the rare class is not ignored; they return a distance to the boundary, not a probability.
"""
from __future__ import annotations

from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SVM_ROWS = 6_000        # kernel SVMs scale with the square of the number of rows


def zoo(seed: int = 0) -> dict[str, tuple[object, str]]:
    """name -> (unfitted model, family). The order is from simplest to most complex."""
    stump = DecisionTreeClassifier(max_depth=1, random_state=seed)
    return {
        "Logistic regression": (LogisticRegression(C=1.0, max_iter=3000), "linear"),
        "Perceptron": (Perceptron(random_state=seed), "linear"),
        "Linear discriminant (LDA)": (LinearDiscriminantAnalysis(), "generative"),
        "Quadratic discriminant (QDA)": (QuadraticDiscriminantAnalysis(reg_param=0.1), "generative"),
        "Gaussian Naive Bayes": (GaussianNB(), "generative"),
        "k-NN, Euclidean (k=75)": (KNeighborsClassifier(75, metric="euclidean"), "neighbours"),
        "k-NN, Manhattan (k=75)": (KNeighborsClassifier(75, metric="manhattan"), "neighbours"),
        "k-NN, cosine (k=75)": (KNeighborsClassifier(75, metric="cosine"), "neighbours"),
        "SVM, linear kernel": (SVC(kernel="linear", C=0.1, class_weight="balanced"), "kernel"),
        "SVM, polynomial kernel": (SVC(kernel="poly", degree=2, C=0.5, class_weight="balanced"), "kernel"),
        "SVM, RBF kernel": (SVC(kernel="rbf", C=0.3, gamma=0.005, class_weight="balanced"), "kernel"),
        "Decision tree (CART)": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=seed), "tree"),
        "Random forest": (RandomForestClassifier(300, min_samples_leaf=20, n_jobs=2, random_state=seed), "bagging"),
        "Extra trees": (ExtraTreesClassifier(300, min_samples_leaf=20, n_jobs=2, random_state=seed), "bagging"),
        "AdaBoost (stumps)": (AdaBoostClassifier(stump, n_estimators=300, learning_rate=0.5, random_state=seed), "boosting"),
        "Gradient boosting": (GradientBoostingClassifier(n_estimators=200, learning_rate=0.08, max_depth=3, subsample=0.8, random_state=seed), "boosting"),
        "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, n_jobs=2,
                                  random_state=seed, eval_metric="logloss"), "boosting"),
        "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, n_jobs=2, random_state=seed, verbose=-1), "boosting"),
        "CatBoost": (CatBoostClassifier(iterations=400, learning_rate=0.06, depth=5, random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False), "boosting"),
        "Neural network (MLP)": (MLPClassifier((32, 16), alpha=1e-3, early_stopping=True, max_iter=200, random_state=seed), "neural"),
        "Explainable boosting (EBM)": (ExplainableBoostingClassifier(interactions=5, outer_bags=4, max_rounds=1500, n_jobs=2, random_state=seed), "interpretable"),
    }
