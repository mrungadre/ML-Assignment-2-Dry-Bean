# 🌱 Dry Bean Classification

An interactive machine learning application for classifying different varieties of dry beans using multiple supervised classification models.

The project includes model training, evaluation, comparison, saved model artifacts, and an interactive Streamlit application for evaluating uploaded test data.

---

## 1. Problem Statement

The objective of this project is to develop a machine learning classification system capable of identifying different varieties of dry beans based on their physical and geometric characteristics.

Multiple classification algorithms are trained and evaluated on the same dataset using Accuracy, AUC, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).

An interactive Streamlit application is developed to allow users to upload test data, select a trained model, generate predictions, evaluate model performance, and compare all implemented models.

---

### Dataset Source

The Dry Bean Dataset was obtained from the UCI Machine Learning Repository.

Official source: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

---

## 2. Dataset Description

### Dataset

The project uses the Dry Bean Dataset for multi-class classification.

The dataset contains measurements describing the physical and geometric characteristics of dry bean samples.

The features used for classification include:

- Area
- Perimeter
- MajorAxisLength
- MinorAxisLength
- AspectRatio
- Eccentricity
- ConvexArea
- EquivDiameter
- Extent
- Solidity
- roundness
- Compactness
- ShapeFactor1
- ShapeFactor2
- ShapeFactor3
- ShapeFactor4

The target variable is:

- Class

The dataset contains seven dry bean classes:

- BARBUNYA
- BOMBAY
- CALI
- DERMASON
- HOROZ
- SEKER
- SIRA

The test dataset used in the application contains 2,723 records and 17 columns, including 16 input features and the target class.

---

## 3. GitHub Repository

GitHub Repository:

https://github.com/mrungadre/ML-Assignment-2-Dry-Bean

The repository contains:

- `app.py`
- `ML_Assignment_2_Dry_Bean.ipynb`
- `requirements.txt`
- `test_data.csv`
- `Dry_Bean_Dataset.xlsx`
- `model/` directory containing saved model artifacts
- `.gitignore`
- `README.md`

---

## 4. Live Streamlit Application

The deployed Streamlit application is available at:

https://mrungadre-ml-assignment-2-dry-bean-app-dyczjd.streamlit.app/

The application is deployed using Streamlit Community Cloud and provides an interactive interface for uploading test data, selecting trained models, generating predictions, evaluating model performance, and comparing all implemented models.

---

## 5. Models Used

Five classification models were implemented and evaluated on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (kNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier

The following evaluation metrics were calculated for every model:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

### Model Comparison

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9214 | 0.9934 | 0.9222 | 0.9214 | 0.9216 | 0.9050 |
| Decision Tree | 0.8920 | 0.9334 | 0.8917 | 0.8920 | 0.8916 | 0.8696 |
| kNN | 0.9166 | 0.9812 | 0.9174 | 0.9166 | 0.9168 | 0.8992 |
| Naive Bayes | 0.8979 | 0.9902 | 0.9007 | 0.8979 | 0.8981 | 0.8773 |
| Random Forest | 0.9207 | 0.9914 | 0.9209 | 0.9207 | 0.9207 | 0.9041 |

---

## 6. Observations on Model Performance

### Logistic Regression

Logistic Regression achieved the highest F1 Score of 0.9216 and the highest Accuracy of 0.9214 among the evaluated models.

It also achieved a very high AUC of 0.9934, indicating strong class-separation capability.

Overall, Logistic Regression provided the best balanced performance across the evaluation metrics.

### Decision Tree

Decision Tree achieved an Accuracy of 0.8920 and an F1 Score of 0.8916.

Its performance was lower than the other major models in this experiment, with an AUC of 0.9334.

The results indicate that the individual Decision Tree model was less effective on this dataset compared with the ensemble and other classification approaches.

### kNN

kNN achieved an Accuracy of 0.9166 and an F1 Score of 0.9168.

Its performance was close to Logistic Regression and Random Forest.

The AUC of 0.9812 also indicates strong classification and class-separation performance.

### Naive Bayes

Naive Bayes achieved an Accuracy of 0.8979 and an F1 Score of 0.8981.

Its AUC of 0.9902 was very high despite its lower Accuracy and F1 Score.

This indicates that the model had strong probability-based class separation but produced fewer correct final classifications than Logistic Regression, kNN, and Random Forest.

### Random Forest

Random Forest achieved an Accuracy of 0.9207 and an F1 Score of 0.9207.

Its performance was very close to Logistic Regression.

It also achieved a high AUC of 0.9914 and MCC of 0.9041, demonstrating strong overall classification performance.

---

## 7. Overall Winner

### 🏆 Logistic Regression

Based on the F1 Score, Logistic Regression is the overall best-performing model for this dataset.

**Best F1 Score: 0.9216**

It also achieved:

- Accuracy: 0.9214
- AUC: 0.9934
- Precision: 0.9222
- Recall: 0.9214
- MCC: 0.9050

Random Forest was a very close second with an F1 Score of 0.9207.

---

## 8. Streamlit Application

The project includes an interactive Streamlit web application.

The application allows users to:

1. Upload labelled test data in CSV format.
2. Preview the uploaded dataset.
3. Select a trained machine learning model.
4. Load the corresponding saved model.
5. Generate predictions.
6. Calculate Accuracy, AUC, Precision, Recall, F1 Score, and MCC.
7. View a classification report.
8. View a confusion matrix.
9. Compare the performance of all implemented models.
10. Visualize F1 Score comparison across models.

---

## 9. Project Structure

```text
ML-Assignment-2-Dry-Bean/

│
├── app.py
├── ML_Assignment_2_Dry_Bean.ipynb
├── requirements.txt
├── README.md
├── test_data.csv
├── Dry_Bean_Dataset.xlsx
│
├── model/
│   ├── decision_tree.pkl
│   ├── knn.pkl
│   ├── label_encoder.pkl
│   ├── logistic_regression.pkl
│   ├── naive_bayes.pkl
│   ├── random_forest.pkl
│   └── scaler.pkl
│
└── .gitignore