import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_X_y
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from xgboost import XGBRegressor, XGBClassifier
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.utils.validation import check_array, check_is_fitted

class ThresholdGuessBinarizer(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        reference_model, 
        random_state: int = 0,
        column_elimination: bool = True

    ):
        self.reference_model = reference_model
        self.random_state = random_state
        self.column_elimination = column_elimination
        
    def fit(self, X, y, columns=None):
        # Store the column names. columns check has to be deone before check_array because it converts X to a numpy array
        self.feature_names_in_ = columns
        if hasattr(X, 'columns'):
            self.feature_names_in_ = X.columns

        # Input validation
        X, y = check_X_y(X, y, accept_sparse=False)
        _, m = X.shape

        # In the case that the user did not provide column names, we create them
        if self.feature_names_in_ is None:
            self.feature_names_in_ = [f'x{i}' for i in range(m)]

        # Store the number of features
        self.n_features_in_ = m

        # Extract the thresholds from the model
        self.reference_model.fit(X, y)
        
        print("Extracting thresholds used in reference model......")
        thresholds = self._extract_threshold(X, y)

        # Perform Dataset thresholding based on found thresholds
        X_thr = np.zeros((X.shape[0], len(thresholds)))
        for i, (j, thresh) in enumerate(thresholds):
            X_thr[:, i] = X[:, j] <= thresh
        X_thr = X_thr.astype(float)

        # Refit the model on the thresholded data
        if self.column_elimination:
            print("Eliminating binarized columns......")
            self.thresholds_ = self.__column_elimination(X_thr, y, thresholds, self.reference_model)
        else:
            self.thresholds_ = thresholds

        self.n_features_out_ = len(self.thresholds_)

        # Return the transformer
        return self

    
    def _extract_threshold(self, X, y):
        thresholds = []
        model = self.reference_model
        
        if isinstance(model, (XGBRegressor, XGBClassifier)):
            tree_df = model.get_booster().trees_to_dataframe() 
            split_nodes = tree_df[tree_df['Split'].notna()]
            for j in range(self.n_features_in_):
                thresholds_j = np.unique(split_nodes[split_nodes['Feature'] == f"f{j}"]['Split'])
                for thresh in thresholds_j:
                    thresholds.append((j, thresh))
                    
        elif isinstance(model, (GradientBoostingRegressor, GradientBoostingClassifier)):
            estimators = model.estimator_
            for j in range(self.n_features_in_):
                thresholds_j = []
                for k in range(len(estimators)):
                    thresholds_j.append(self.__threshold(estimators[k, 0], j))
                thresholds_j = np.unique(np.concatenate(thresholds_j))
                for thresh in thresholds_j:
                    thresholds.append((j, thresh))
                    
        elif isinstance(model, (CatBoostRegressor, CatBoostClassifier)):
            for j in range(self.n_features_in_):
                stat = model.calc_feature_statistics(
                    data=X,
                    target=y,
                    feature=j,
                    plot=False
                )
                thresholds_j = np.unique(stat['borders'])
                for thresh in thresholds_j:
                    thresholds.append((j, thresh))
                
        else:
            raise TypeError(f"Unsupported model type: {type(model)}.")
        
        return thresholds
    
    def get_feature_names_out(self, *args, **params):
        """
        Generates the names of the transformed features. This is necessary to 
        provide the `set_output` api that enables SciKit-Learn Transformers to
        return DataFrames (with named columns) instead of ndarrays.
        """
        check_is_fitted(self, ['n_features_in_', 'feature_names_in_', 'thresholds_', 'n_features_out_'])
        return [f'{self.feature_names_in_[j]} <= {thresh}' for j, thresh in self.thresholds_]

    

    def transform(self, X):
        """
        Transform X using the thresholds found by the Gradient Boosting Classifier.

        Parameters
        ----------
        X: array-like of shape [n_samples, n_features]
            The data to encode.

        Returns
        -------
        Xt: ndarray of shape [n_samples, n_features_out_]
            Transformed input.
        """
        # Check is fit had ben called
        check_is_fitted(self, ['n_features_in_', 'feature_names_in_', 'thresholds_', 'n_features_out_'])
        
        # Input validation
        X = check_array(X, accept_sparse=False)

        # Check that the input is of the same shape as the one passed
        # during fit.
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but ThresholdBinarizer is expecting {self.n_features_in_} features as input")

        return np.concatenate([np.atleast_2d(X[:, j] <= thresh).T for j, thresh in self.thresholds_], axis=1).astype(float)
    
    def __threshold(self, estimator, feature):
        """
        Returns the threshold of the estimator for the given feature if it exists.
        """
        f = estimator.tree_.feature
        t = estimator.tree_.threshold
        return t[f==feature]
    
    def __column_elimination(self, X, y, thresholds, clf):
        """
        Iteratively removes the least important feature until the score of the model
        decreases. Returns the remaining thresholds.
        """
        # Check is fit had ben called
        check_is_fitted(self, ['n_features_in_', 'feature_names_in_'])
        
        # Fit the model on the thresholded data
        clf.fit(X, y)
        base_score = clf.score(X, y)

        # Column elimination procedure
        curr_score = np.inf
        i = 0
        last_removed = None
        max_iter = len(thresholds) - 1
        while curr_score >= base_score and i < max_iter and clf.feature_importances_.size > 0:
            # Find the least important feature
            least_important = np.argmin(clf.feature_importances_)
            last_removed = (X[:, least_important], thresholds[least_important])
            # Remove the least important feature
            X = np.delete(X, least_important, axis=1)
            thresholds.remove(thresholds[least_important])
            # Re-fit the model
            clf.fit(X, y)
            # Update the current score
            curr_score = clf.score(X, y)
            i += 1
        
        # Add the last removed feature back
        if last_removed is not None:
            thresholds.append(last_removed[1])
        
        return thresholds
    
    def feature_map(self):
        """
        Extracts the mapping of original features to the transformed features. This can be passed to 
        the GOSDTClassifier to generate N-ary trees.
        
        Returns
        -------
        ret : dict
            A dictionary where the keys are the original feature indices and the values are the indices
            of the transformed features that correspond to the original feature.
        """
        
        # Check if fit had been called
        check_is_fitted(self, ['feature_names_in_', 'n_features_in_', 'thresholds_', 'n_features_out_'])
        
        # Create the feature map
        ret = {}
        for i, (j, _) in enumerate(self.thresholds_):
            if j not in ret:
                ret[j] = [i]
            else:
                ret[j].append(i)        
                
        return ret
        