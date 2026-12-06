import numpy as np
from sklearn.preprocessing import StandardScaler

def scaled_data(X_train,X_val,X_test):
    scaler=StandardScaler()
    train_2d=X_train.reshape(-1,X_train.shape[-1])
    scaler.fit(train_2d)
    def transform(X):
        original_shape=X.shape
        X_2d=X.reshape(-1,original_shape[-1])
        X_scaled=scaler.transform(X_2d)
        return X_scaled.reshape(original_shape)

    X_train_scaled=transform(X_train)
    X_val_scaled=transform(X_val)
    X_test_scaled=transform(X_test)
    return X_train_scaled,X_val_scaled,X_test_scaled,scaler


