import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import load_dataset
from src.preprocessing import scaled_data
from src.model import build_model

os.makedirs("models",exist_ok=True)
os.makedirs("outputs",exist_ok=True)

X_train,y_train,subjects_train,X_test,y_test,_=load_dataset()

print("Training data:", X_train.shape)
print("Training labels:", y_train.shape)
print("Testing data:", X_test.shape)

splitter=GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=420)

train_idx,val_idx=next(splitter.split(X_train,y_train,groups=subjects_train))

X_tr, X_val = X_train[train_idx], X_train[val_idx]
y_tr, y_val = y_train[train_idx], y_train[val_idx]


X_tr, X_val, X_test, scaler = scaled_data(
    X_tr, X_val, X_test
)

joblib.dump(scaler,"models/scaler.pkl")

model=build_model()

model.summary()

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001
    ),

    ModelCheckpoint(
        filepath="models/best_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

]

history=model.fit(
    X_tr,
    y_tr,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

from tensorflow.keras.models import load_model


best_model = load_model("models/best_model.keras")

best_model.save("models/har_lstm.keras")

# 8. Plot training history
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/training_history.png")
plt.show()

print("Training completed!")
