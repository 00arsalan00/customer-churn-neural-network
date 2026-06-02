# Customer Churn Prediction Using a Neural Network

This project builds a beginner-friendly feed-forward neural network to predict whether a customer is likely to churn. It uses a customer churn dataset with features such as gender, senior citizen status, tenure, monthly charges, contract type, payment method, and total charges.

The main goal of this project is not only to train a neural network, but also to understand the full machine learning workflow: data exploration, preprocessing, train-test splitting, feature scaling, model training, class imbalance handling, and model evaluation.

## Project Overview

Customer churn prediction is a binary classification problem.

The model predicts:

```text
0 = Customer did not churn
1 = Customer churned
```

The project starts with a basic neural network and then improves the training process using class weights because the dataset is imbalanced.

## Dataset

Dataset file:

```text
data/Bank_Churn_Classification_Dataset.csv
```

Columns used:

```text
Gender
SeniorCitizen
Tenure
MonthlyCharges
Contract
PaymentMethod
TotalCharges
Churn
```

Columns removed:

```text
Unnamed: 0
CustomerID
```

These columns were removed because they are identifiers and do not provide useful predictive patterns for the neural network.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- Seaborn
- Joblib

## Workflow

1. Load the dataset
2. Explore shape, data types, and churn distribution
3. Remove unnecessary columns
4. Encode categorical features using one-hot encoding
5. Separate features and label
6. Split data into training and testing sets
7. Scale features using `StandardScaler`
8. Build a feed-forward neural network
9. Train the model
10. Evaluate using confusion matrix and classification report
11. Handle class imbalance using class weights
12. Compare baseline and improved results

## Feature And Label Separation

The input features are stored in `X`:

```python
X = df_encoded.drop("Churn", axis=1)
```

The target label is stored in `y`:

```python
y = df_encoded["Churn"]
```

Final feature shape:

```text
X shape: (10000, 10)
y shape: (10000,)
```

This means the model uses 10 input features for each of the 10,000 customers.

## Train-Test Split

The dataset was split into 80% training data and 20% testing data.

```text
X_train: (8000, 10)
X_test:  (2000, 10)
y_train: (8000,)
y_test:  (2000,)
```

Stratified splitting was used to preserve the churn ratio in both training and testing data.

## Neural Network Architecture

The final neural network is a plain feed-forward model:

```text
Input layer: 10 features
Hidden layer 1: 16 neurons, ReLU activation
Hidden layer 2: 8 neurons, ReLU activation
Output layer: 1 neuron, Sigmoid activation
```

Model code:

```python
model = Sequential([
    Dense(16, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    Dense(8, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

The model has 321 trainable parameters.

## Model Evaluation

The first model achieved around 73% accuracy, but the confusion matrix showed that it predicted every customer as non-churn.

Baseline confusion matrix:

```text
[[1466    0]
 [ 534    0]]
```

This means the model missed all churn customers.

Because the dataset is imbalanced, accuracy alone was misleading. The dataset contains many more non-churn customers than churn customers.

## Handling Class Imbalance

Class weights were used to make the model pay more attention to churn customers.

Computed class weights:

```text
Class 0: 0.6821
Class 1: 1.8727
```

After applying class weights, the model started detecting churn customers.

Class-weighted model confusion matrix:

```text
[[755 711]
 [276 258]]
```

Classification report for the churn class:

```text
Precision: 0.27
Recall:    0.48
F1-score:  0.34
```

## Key Learning

The biggest lesson from this project is that accuracy can be misleading in imbalanced classification problems.

The baseline model had 73% accuracy, but it failed to detect churn customers. After using class weights, the model detected 48% of churn customers, making it more useful for a churn prediction use case.

In a real business setting, recall is important because missing customers who are likely to churn can lead to revenue loss.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebooks:

```text
notebooks/01_data_exploration_and_preprocessing.ipynb
notebooks/02_neural_network.ipynb
```

Run the cells in order.

## Project Structure

```text
churn-neural-network/
├── data/
│   └── Bank_Churn_Classification_Dataset.csv
├── models/
├── notebooks/
│   ├── 01_data_exploration_and_preprocessing.ipynb
│   └── 02_neural_network.ipynb
├── outputs/
├── README.md
└── requirements.txt
```

## Resume Summary

Built a feed-forward neural network for customer churn prediction using TensorFlow and Scikit-learn. Performed data preprocessing, one-hot encoding, feature scaling, train-test splitting, class imbalance handling with class weights, and model evaluation using confusion matrix, precision, recall, and F1-score.
