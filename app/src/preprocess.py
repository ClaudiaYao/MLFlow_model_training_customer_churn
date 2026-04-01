import pandas as pd 
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

class MyCustomPreprocessor():
    """Manually specify column types"""
    
    def __init__(self, binary_cols=None, ohe_cols=None, numeric_cols=None):
        self.binary_cols = binary_cols or []
        self.ohe_cols = ohe_cols or []
        self.numeric_cols = numeric_cols or []
        
        self.fitted = False
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.total_charges_median = None
        self.one_hot_columns = None
    
    def fit(self, X, y=None):
        X_temp = X.copy()
        
        # Handle TotalCharges
        if 'TotalCharges' in X_temp.columns:
            X_temp['TotalCharges'] = pd.to_numeric(X_temp['TotalCharges'], errors='coerce')
            self.total_charges_median = X_temp['TotalCharges'].median()
            X_temp['TotalCharges'] = X_temp['TotalCharges'].fillna(self.total_charges_median)
        
        # Fit LabelEncoders for binary columns
        for col in self.binary_cols:
            if col in X_temp.columns:
                le = LabelEncoder()
                le.fit(X_temp[col].astype(str))
                self.label_encoders[col] = le
                X_temp[col] = le.transform(X_temp[col].astype(str))
        
        # ONE-HOT ENCODE ALL SPECIFIED COLUMNS IN ONE SHOT
        # This applies pd.get_dummies to all columns in self.ohe_cols at once
        X_temp = pd.get_dummies(X_temp, columns=self.ohe_cols, drop_first=True)
        
        # Store resulting columns for consistency in transform
        self.one_hot_columns = X_temp.columns.tolist()
        
        # Fit scaler on numeric columns
        if self.numeric_cols:
            numeric_data = X_temp[self.numeric_cols]
            self.scaler.fit(numeric_data)
        
        self.fitted = True
        return self
    
    def transform(self, X):
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted before transform")
        
        X_transformed = X.copy()
        
        # Handle TotalCharges
        if 'TotalCharges' in X_transformed.columns:
            X_transformed['TotalCharges'] = pd.to_numeric(X_transformed['TotalCharges'], errors='coerce')
            X_transformed['TotalCharges'] = X_transformed['TotalCharges'].fillna(self.total_charges_median)
        
        # Apply LabelEncoders
        for col in self.binary_cols:
            if col in X_transformed.columns:
                X_transformed[col] = self.label_encoders[col].transform(X_transformed[col].astype(str))
        
        # ONE-HOT ENCODE ALL COLUMNS IN ONE SHOT (same as fit)
        X_transformed = pd.get_dummies(X_transformed, columns=self.ohe_cols, drop_first=True)
        
        # Align columns with training data
        X_transformed = X_transformed.reindex(columns=self.one_hot_columns, fill_value=0)
        
        # Scale numeric features
        if self.numeric_cols:
            X_transformed[self.numeric_cols] = self.scaler.transform(X_transformed[self.numeric_cols])
        
        return X_transformed
    
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)