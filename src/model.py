
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)


def build_model():

    model = Sequential([

        Input(shape=(128, 9)),

        LSTM(
            64,
            return_sequences=True
        ),

        Dropout(0.3),

        LSTM(32),

        Dropout(0.3),

        Dense(32, activation="relu"),

        Dense(6, activation="softmax")

    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
