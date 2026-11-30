# Grape Disease Detection Using CNN

## Project Overview

This project uses a Convolutional Neural Network (CNN) to classify grape leaf images into four disease and health categories.

## Dataset

- Source: [Kaggle - Augmented Grape Disease Detection Dataset](https://www.kaggle.com/datasets/rm1000/augmented-grape-disease-detection-dataset)
- Total images: 12,000
- Training images: 9,600
- Test images: 2,400
- Image size: 128 × 128 × 3
- Number of classes: 4

## Classes

- Leaf Blight
- ESCA
- Black Rot
- Healthy

## Model Architecture

- Sequential CNN
- 5 Conv2D layers
- 5 MaxPooling2D layers
- Batch Normalization
- Dropout
- L2 Regularization
- Dense layers
- Softmax output layer
- Adam optimizer
- Sparse Categorical Crossentropy

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 97.75% |
| Precision (Macro) | 98% |
| Recall (Macro) | 98% |
| F1-score (Macro) | 98% |
| Correct Predictions | 2346 |
| Incorrect Predictions | 54 |

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Pillow
- Streamlit

## Project Files

- `app.py` — Streamlit web application
- `grape_disease_cnn.keras` — Trained CNN model
- `requirements.txt` — Required Python libraries
- `README.md` — Project documentation

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Limitations

The test dataset was also used for validation. Potential data leakage between augmented images may affect the reported performance.

## Conclusion

The CNN model achieved 97.75% accuracy and demonstrated strong classification performance under the selected experimental conditions.
