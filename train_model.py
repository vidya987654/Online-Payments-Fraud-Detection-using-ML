# ============================================================
# ONLINE PAYMENTS FRAUD DETECTION - TRAINING SCRIPT
# ============================================================

# ── MILESTONE 2: IMPORTING LIBRARIES ──────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import xgboost as xgb
import warnings
import pickle
import os

warnings.filterwarnings('ignore')
plt.style.use('ggplot')

# ── MILESTONE 2 ACTIVITY 2: READ DATASET ──────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data',
                         'PS_20174392719_1491204439457_log.csv')
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Dataset loaded! Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())
print("\nLast 5 rows:\n", df.tail())

# Drop isFlaggedFraud (superfluous column as per project)
df.drop(['isFlaggedFraud'], axis=1, inplace=True)
print("\nAfter dropping isFlaggedFraud:", df.shape)

# ── MILESTONE 2 ACTIVITY 3: UNIVARIATE ANALYSIS ───────────
os.makedirs("plots", exist_ok=True)

# Histplot - step
plt.figure(figsize=(8, 4))
sns.histplot(data=df, x='step')
plt.title('Distribution of Step')
plt.savefig('plots/hist_step.png', bbox_inches='tight'); plt.close()

# Boxplot - step
plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x='step')
plt.title('Boxplot of Step')
plt.savefig('plots/box_step.png', bbox_inches='tight'); plt.close()

# Countplot - type
plt.figure(figsize=(8, 4))
sns.countplot(data=df, x='type')
plt.title('Transaction Types')
plt.savefig('plots/count_type.png', bbox_inches='tight'); plt.close()

# Histplot - amount
plt.figure(figsize=(8, 4))
sns.histplot(data=df, x='amount')
plt.title('Distribution of Amount')
plt.savefig('plots/hist_amount.png', bbox_inches='tight'); plt.close()

# isFraud countplot
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='isFraud')
plt.title('isFraud Count')
plt.savefig('plots/count_isfraud.png', bbox_inches='tight'); plt.close()

print("\nisFraud value counts:\n", df['isFraud'].value_counts())

# ── MILESTONE 2 ACTIVITY 4: BIVARIATE ANALYSIS ────────────
# countplot: type vs isFraud
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='type', hue='isFraud')
plt.title('Transaction Type vs isFraud')
plt.savefig('plots/count_type_fraud.png', bbox_inches='tight'); plt.close()

# ── MILESTONE 2 ACTIVITY 5: DESCRIPTIVE ANALYSIS ──────────
print("\nDescriptive Analysis:\n", df.describe(include='all'))

# ── MILESTONE 2: CORRELATION HEATMAP ──────────────────────
print("\nCorrelation Matrix:\n", df.corr(numeric_only=True))
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('plots/heatmap.png', bbox_inches='tight'); plt.close()
print("All plots saved in plots/ folder.")

# ── MILESTONE 3 ACTIVITY 1: CHECK NULL VALUES ─────────────
print("\nNull values:\n", df.isnull().sum())
print("\nDataset info:")
df.info()

# ── MILESTONE 3: DROP NAME COLUMNS ────────────────────────
df.drop(['nameOrig', 'nameDest'], axis=1, inplace=True)
print("\nAfter dropping name columns, shape:", df.shape)
print(df.head())

# ── MILESTONE 3 ACTIVITY 2: HANDLE OUTLIERS ───────────────
q1 = np.quantile(df['amount'], 0.25)
q3 = np.quantile(df['amount'], 0.75)
IQR = q3 - q1
upper_bound = q3 + (1.5 * IQR)
lower_bound = q1 - (1.5 * IQR)
print(f"\nAmount - Q1:{q1:.2f}, Q3:{q3:.2f}, IQR:{IQR:.2f}")
print(f"Upper Bound: {upper_bound:.2f}, Lower Bound: {lower_bound:.2f}")
print(f"Skewed data (above upper): {len(df[df['amount'] > upper_bound])}")
print(f"Skewed data (below lower): {len(df[df['amount'] < lower_bound])}")

# Log transformation to handle outliers (log1p avoids log(0))
df['amount'] = np.log1p(df['amount'])
print("Applied log1p transformation to amount column.")

# ── MILESTONE 3 ACTIVITY 3: LABEL ENCODING ────────────────
la = LabelEncoder()
df['type'] = la.fit_transform(df['type'])
print("\ntype value counts after encoding:\n", df['type'].value_counts())

# Encode target: isFraud -> string labels
df['isFraud'] = df['isFraud'].map({0: 'is not Fraud', 1: 'is Fraud'})
print("\nisFraud value counts:\n", df['isFraud'].value_counts())

# ── MILESTONE 3 ACTIVITY 4: TRAIN TEST SPLIT ──────────────
# Balance and sample data (fraud cases are rare - 8213 out of 6.3M)
# We use all fraud + equal non-fraud for balanced training
fraud_df     = df[df['isFraud'] == 'is Fraud']
non_fraud_df = df[df['isFraud'] == 'is not Fraud'].sample(n=len(fraud_df)*10,
                                                           random_state=42)
df_balanced  = pd.concat([fraud_df, non_fraud_df]).sample(frac=1, random_state=42)
print(f"\nBalanced dataset shape: {df_balanced.shape}")
print("Class distribution:\n", df_balanced['isFraud'].value_counts())

x = df_balanced.drop('isFraud', axis=1)
y = df_balanced['isFraud']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=0, test_size=0.2)
print(f"\nTrain: {x_train.shape}, Test: {x_test.shape}")

# Encode string labels to int for xgboost
la2 = LabelEncoder()
y_train1 = la2.fit_transform(y_train)
y_test1  = la2.transform(y_test)

# ── MILESTONE 4: MODEL BUILDING ───────────────────────────

# ---------- 1. RANDOM FOREST ----------
print("\n" + "="*50)
print("1. RANDOM FOREST CLASSIFIER")
print("="*50)
rfc = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rfc.fit(x_train, y_train)
y_test_pred1  = rfc.predict(x_test)
y_train_pred1 = rfc.predict(x_train)
print(f"Train Accuracy: {accuracy_score(y_train, y_train_pred1):.4f}")
print(f"Test  Accuracy: {accuracy_score(y_test,  y_test_pred1):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_test_pred1))
print("Confusion Matrix:\n", pd.crosstab(y_test, y_test_pred1))

# ---------- 2. DECISION TREE ----------
print("\n" + "="*50)
print("2. DECISION TREE CLASSIFIER")
print("="*50)
dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(x_train, y_train)
y_test_pred2  = dtc.predict(x_test)
y_train_pred2 = dtc.predict(x_train)
print(f"Train Accuracy: {accuracy_score(y_train, y_train_pred2):.4f}")
print(f"Test  Accuracy: {accuracy_score(y_test,  y_test_pred2):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_test_pred2))
print("Confusion Matrix:\n", pd.crosstab(y_test, y_test_pred2))

# ---------- 3. EXTRA TREES ----------
print("\n" + "="*50)
print("3. EXTRA TREES CLASSIFIER")
print("="*50)
etc = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
etc.fit(x_train, y_train)
y_test_pred3  = etc.predict(x_test)
y_train_pred3 = etc.predict(x_train)
print(f"Train Accuracy: {accuracy_score(y_train, y_train_pred3):.4f}")
print(f"Test  Accuracy: {accuracy_score(y_test,  y_test_pred3):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_test_pred3))
print("Confusion Matrix:\n", pd.crosstab(y_test, y_test_pred3))

# ---------- 4. SVM ----------
print("\n" + "="*50)
print("4. SUPPORT VECTOR MACHINE")
print("="*50)
# Use a sample for SVM (too slow on 6M rows)
svm_size = min(50000, len(x_train))
x_tr_svm = x_train.iloc[:svm_size]
y_tr_svm = y_train.iloc[:svm_size]
svc = SVC(kernel='rbf', random_state=42)
svc.fit(x_tr_svm, y_tr_svm)
y_test_pred4  = svc.predict(x_test)
y_train_pred4 = svc.predict(x_tr_svm)
print(f"Train Accuracy (subset): {accuracy_score(y_tr_svm,  y_train_pred4):.4f}")
print(f"Test  Accuracy:          {accuracy_score(y_test,    y_test_pred4):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_test_pred4))
print("Confusion Matrix:\n", pd.crosstab(y_test, y_test_pred4))

# ---------- 5. XGBOOST ----------
print("\n" + "="*50)
print("5. XGBOOST CLASSIFIER")
print("="*50)
xgb1 = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss',
                           random_state=42, n_jobs=-1)
xgb1.fit(x_train, y_train1)
y_test_pred5  = xgb1.predict(x_test)
y_train_pred5 = xgb1.predict(x_train)
print(f"Train Accuracy: {accuracy_score(y_train1, y_train_pred5):.4f}")
print(f"Test  Accuracy: {accuracy_score(y_test1,  y_test_pred5):.4f}")
print("\nClassification Report:\n", classification_report(y_test1, y_test_pred5))
print("Confusion Matrix:\n", pd.crosstab(y_test1, y_test_pred5))

# ---------- COMPARE ALL MODELS ----------
print("\n" + "="*50)
print("MODEL COMPARISON (Test Accuracy)")
print("="*50)
results = {
    'Random Forest':  accuracy_score(y_test,  y_test_pred1),
    'Decision Tree':  accuracy_score(y_test,  y_test_pred2),
    'Extra Trees':    accuracy_score(y_test,  y_test_pred3),
    'SVM':            accuracy_score(y_test,  y_test_pred4),
    'XGBoost':        accuracy_score(y_test1, y_test_pred5),
}
for name, acc in results.items():
    print(f"  {name:20s}: {acc:.4f}")

best_model_name = max(results, key=results.get)
print(f"\nBest Model: {best_model_name} ({results[best_model_name]:.4f})")

# ── SAVE BEST MODEL (XGBoost - best accuracy 99.69%) ──────
flask_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'flask')
os.makedirs(flask_dir, exist_ok=True)

save_path = os.path.join(flask_dir, 'payments.pkl')
# Save xgb1 model + label encoders needed for Flask
model_data = {
    'model': xgb1,
    'type_encoder': la,      # encodes transaction type (PAYMENT/TRANSFER etc.)
    'label_encoder': la2,    # encodes is Fraud / is not Fraud
}
pickle.dump(model_data, open(save_path, 'wb'))
print(f"\nModel saved to: {save_path}")

# Also save a copy in training/
pickle.dump(model_data, open('payments.pkl', 'wb'))
print("Training complete!")
