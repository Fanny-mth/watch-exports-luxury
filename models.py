"""Model factories. Each function returns a fresh, unfitted scikit-learn estimator,
so that walk_forward() can re-estimate it from scratch at every step.

All penalties (Ridge, Lasso, logistic) are tuned inside each training window
with time-ordered folds (TimeSeriesSplit), never with shuffled folds.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as cfg


def _cv():
    return TimeSeriesSplit(n_splits=cfg.INNER_SPLITS)


# ---------------- regression ----------------
def historical_mean():
    """Benchmark: predict the average return of the training window."""
    return DummyRegressor(strategy="mean")


def ols():
    return make_pipeline(StandardScaler(), LinearRegression())


def ridge():
    return make_pipeline(StandardScaler(),
                         RidgeCV(alphas=np.logspace(-2, 5, 40), cv=_cv()))


def lasso():
    return make_pipeline(StandardScaler(),
                         LassoCV(cv=_cv(), max_iter=50_000, random_state=cfg.RANDOM_STATE))


def pcr(export_columns: list[str], n_components: int = 3):
    """Principal-component regression: the export variables are summarised by
    their first principal components, the controls are kept as they are."""
    def make():
        summarise = ColumnTransformer(
            [("exports", make_pipeline(StandardScaler(), PCA(n_components=n_components)),
              export_columns)],
            remainder=StandardScaler(),
        )
        return make_pipeline(summarise, LinearRegression())
    return make


REGRESSION_MODELS = {"OLS": ols, "Ridge": ridge, "Lasso": lasso}


# ---------------- classification ----------------
def majority_class():
    """Benchmark: always predict the most frequent direction of the training window."""
    return DummyClassifier(strategy="prior")


def logistic():
    """L2-penalised logistic regression; the penalty strength C is chosen by
    time-ordered cross-validation on the log-loss."""
    return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5_000)),
                        {"logisticregression__C": np.logspace(-3, 2, 12)},
                        cv=_cv(), scoring="neg_log_loss")


def random_forest():
    return RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=10,
                                  max_features="sqrt", random_state=cfg.RANDOM_STATE,
                                  n_jobs=-1)


CLASSIFICATION_MODELS = {"Logistic": logistic, "Random forest": random_forest}
