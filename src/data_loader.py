from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "UCI HAR Dataset"

SIGNAL_NAMES=[
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z"
]

ACTIVITY_NAMES = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

def load_data(split):
    signal_dir=DATA_DIR/split/"Inertial Signals"
    if not signal_dir.exists():
        raise FileNotFoundError(
            f"Sensor directory not found: {signal_dir}"
        )
    signals=[]
    for signal in SIGNAL_NAMES:
        file_path = signal_dir / f"{signal}_{split}.txt"

        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        data = np.loadtxt(file_path)
        signals.append(data)

    X = np.stack(signals, axis=-1)
    y=np.loadtxt(
        DATA_DIR/split/f"y_{split}.txt"
    ).astype(int)-1
    subjects=np.loadtxt(
        DATA_DIR/split/f"subject_{split}.txt"
    ).astype(int)
    return X,y,subjects

def load_dataset():
    X_train, y_train, subjects_train = load_data("train")

    X_test, y_test, subjects_test = load_data("test")

    return (
        X_train,
        y_train,
        subjects_train,
        X_test,
        y_test,
        subjects_test
    )