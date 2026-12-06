
# Human Activity Recognition using LSTM

## Overview

A deep learning project that classifies human activities
using smartphone accelerometer and gyroscope data.

## Activities

1. Walking
2. Walking Upstairs
3. Walking Downstairs
4. Sitting
5. Standing
6. Laying

## Dataset

UCI Human Activity Recognition Using Smartphones Dataset.

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## Architecture

Input (128, 9)
    |
LSTM (64)
    |
Dropout (0.3)
    |
LSTM (32)
    |
Dropout (0.3)
    |
Dense (32, ReLU)
    |
Dense (6, Softmax)

## Installation

pip install -r requirements.txt

Download and extract the UCI HAR dataset into data/.

## Usage

Train:
python main.py train

Evaluate:
python main.py evaluate

Predict:
python main.py predict --index 10

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
