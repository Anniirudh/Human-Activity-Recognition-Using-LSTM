import joblib
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
from src.data_loader import load_dataset,ACTIVITY_NAMES

_,_,_,X_test,y_test,_=load_dataset()

scaler=joblib.load("models/scaler.pkl")
shape=X_test.shape
X_test=scaler.transform(X_test.reshape(-1,shape[-1])).reshape(shape)

model=load_model("models/har_lstm.keras")

probabilities=model.predict(X_test)
y_pred=probabilities.argmax(axis=1)

accuracy=accuracy_score(y_test,y_pred)
print("Test Accuracy:",accuracy)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=ACTIVITY_NAMES
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=ACTIVITY_NAMES
)

display.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Human Activity Recognition")
plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")
plt.show()
