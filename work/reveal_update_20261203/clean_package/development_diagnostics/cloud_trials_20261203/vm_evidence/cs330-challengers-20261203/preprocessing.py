"""Exact training-only clipping class reused from the preserved project source."""
import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin
class TrainingWinsorizer(BaseEstimator, TransformerMixin):
    """Learn extreme-value bounds from the fit partition only, then reuse them."""
    def __init__(self, lower=.01, upper=.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        a = np.asarray(X, dtype=float)
        if np.isnan(a).all(axis=0).any():
            raise ValueError('A selected field is all-missing in the fit partition')
        self.lower_ = np.nanquantile(a, self.lower, axis=0)
        self.upper_ = np.nanquantile(a, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)
