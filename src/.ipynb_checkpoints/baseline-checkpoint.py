import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.base import BaseEstimator, ClassifierMixin
from osrt import OSRT
from gosdt import GOSDTClassifier

class CatBoostWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, cat_features=None, estimator=CatBoostClassifier, **kwargs):
        self.cat_features = cat_features
        self.model = estimator()
        self.model.set_params(**kwargs)
    
    def fit(self, X, y):
        self.model.fit(X, y, cat_features=self.cat_features, verbose=0)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)

class OSRTRegressor(BaseEstimator, ClassifierMixin):
    def __init__(self, **kwargs):
        self.config = kwargs
    
    def set_params(self, **kwargs):
        for k, v in kwargs.items():
            self.config[k] = v
        

    def fit(self, X, y):
        self.model = OSRT(configuration=self.config)
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)

    def score(self, X, y):
        # this returns mse not r2
        return self.model.score(X, y)
    
    