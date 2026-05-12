# Online Payments Fraud Detection using ML

## Project Structure
```
online_payments_fraud_detection/
│
├── data/
│   └── PS_20174392719_1491204439457_log.csv   ← Kaggle dataset (download separately)
│
├── flask/
│   ├── templates/
│   │   ├── home.html       ← Home page
│   │   ├── predict.html    ← Input form page
│   │   └── submit.html     ← Prediction result page
│   ├── app.py              ← Flask web application
│   └── payments.pkl        ← Saved ML model (auto-generated after training)
│
├── training/
│   ├── train_model.py      ← Full training script (all 5 models)
│   └── payments.pkl        ← Copy of saved model
│
├── requirements.txt
└── README.md
```

## Setup Instructions

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset
- Go to: https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset
- Download `PS_20174392719_1491204439457_log.csv`
- Place it inside the `data/` folder

### Step 3: Train the Model
```bash
cd training/
python train_model.py
```
This will:
- Load and analyse the dataset
- Preprocess data (handle outliers, label encoding)
- Train 5 models: Random Forest, Decision Tree, Extra Trees, SVM, XGBoost
- Compare accuracy of all models
- Save the best model (XGBoost ~99.69%) as `payments.pkl` in flask/

### Step 4: Run the Flask App
```bash
cd flask/
python app.py
```
- Open browser and go to: http://127.0.0.1:5000
- Click **Predict** → Fill in transaction details → Get fraud prediction

## Models & Accuracy

| Model            | Test Accuracy |
|------------------|--------------|
| Random Forest    | ~99.51%      |
| Decision Tree    | ~99.58%      |
| Extra Trees      | ~99.25%      |
| SVM              | ~96.02%      |
| **XGBoost** ✅   | **~99.69%**  |

## Dataset Features
| Column         | Description                               |
|----------------|-------------------------------------------|
| step           | 1 unit = 1 hour (1 to 743)               |
| type           | CASH_IN / CASH_OUT / DEBIT / PAYMENT / TRANSFER |
| amount         | Transaction amount                        |
| oldbalanceOrg  | Sender balance before transaction         |
| newbalanceOrig | Sender balance after transaction          |
| oldbalanceDest | Recipient balance before transaction      |
| newbalanceDest | Recipient balance after transaction       |
| isFraud        | Target: 1=Fraud, 0=Not Fraud             |
