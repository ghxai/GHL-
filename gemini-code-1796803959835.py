# ==============================================================================
# المسار الثاني: الكشف الذكي عن الاحتيال في الدفع الإلكتروني (FinTech)
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

# ------------------------------------------------------------------------------
# 1. تحميل البيانات والاستكشاف الأولي (EDA)
# ------------------------------------------------------------------------------
train_df = pd.read_csv('iraq_fraud_train (1).csv')
test_df = pd.read_csv('iraq_fraud_test.csv')

print(f"أبعاد بيانات التدريب قبل التنظيف: {train_df.shape}")
print(f"أبعاد بيانات الاختبار قبل التنظيف: {test_df.shape}")
print(f"عدد الصفوف المكررة في التدريب: {train_df.duplicated().sum()}")

# ------------------------------------------------------------------------------
# 2. دالة تنظيف البيانات وتوحيد القيم واكتشاف القيم الشاذة (Data Cleaning)
# ------------------------------------------------------------------------------
def clean_fraud_data(df, is_train=True):
    df = df.copy()
    
    # 2.1 حذف الصفوف المكررة في بيانات التدريب فقط
    if is_train:
        df = df.drop_duplicates().reset_index(drop=True)
    
    # 2.2 توحيد أسماء المدن العراقية (العربية والإنجليزية وحالة الأحرف والمسافات)
    city_mapping = {
        'baghdad': 'Baghdad', 'بغداد': 'Baghdad',
        'basra': 'Basra', 'البصرة': 'Basra',
        'erbil': 'Erbil', 'أربيل': 'Erbil',
        'sulaymaniyah': 'Sulaymaniyah', 'السليمانية': 'Sulaymaniyah',
        'najaf': 'Najaf', 'النجف': 'Najaf',
        'karbala': 'Karbala', 'كربلاء': 'Karbala',
        'nineveh': 'Nineveh', 'نينوى': 'Nineveh'
    }
    df['City'] = (
        df['City'].astype(str).str.strip().str.lower()
        .map(city_mapping)
        .fillna(df['City'].astype(str).str.strip().str.title())
    )
    
    # 2.3 توحيد أسماء وسائل الدفع
    payment_mapping = {
        'zaincash': 'ZainCash', 'zain cash': 'ZainCash',
        'qicard': 'QiCard', 'qi_card': 'QiCard', 'qi card': 'QiCard',
        'mastercard_rafidain': 'MasterCard_Rafidain', 'mastercard rafidain': 'MasterCard_Rafidain',
        'fib_card': 'FIB_Card', 'fib card': 'FIB_Card',
        'asiahawala': 'AsiaHawala', 'asia hawala': 'AsiaHawala'
    }
    df['Payment_Method'] = (
        df['Payment_Method'].astype(str).str.strip().str.lower()
        .map(payment_mapping)
        .fillna(df['Payment_Method'].astype(str).str.strip())
    )
    
    # تنظيف المسافات الزائدة في باقي الأعمدة النصية
    df['Merchant_Category'] = df['Merchant_Category'].astype(str).str.strip()
    df['Device_Type'] = df['Device_Type'].apply(lambda x: x.strip() if isinstance(x, str) else x)
    
    # 2.4 تحويل القيم الشاذة غير المنطقية إلى NaN لمعالجتها داخل الـ Pipeline بدون تسرب بيانات
    # المبلغ بالدينار العراقي: استبعاد القيم <= 0 أو الأرقام الوهمية المتطرفة (>= 100 مليون دينار)
    df.loc[(df['Amount_IQD'] <= 0) | (df['Amount_IQD'] >= 1e8), 'Amount_IQD'] = np.nan
    
    # المسافة عن المنزل: استبعاد المسافات السالبة أو المستحيلة جغرافياً (> 5,000 كم)
    df.loc[(df['Distance_From_Home_km'] < 0) | (df['Distance_From_Home_km'] > 5000), 'Distance_From_Home_km'] = np.nan
    
    # عمر الحساب بالأيام: استبعاد القيم السالبة أو المتطرفة (> 10,000 يوم)
    df.loc[(df['Account_Age_Days'] < 0) | (df['Account_Age_Days'] > 10000), 'Account_Age_Days'] = np.nan
    
    # الساعة وعدد المعاملات: التحقق من النطاق المنطقي
    df.loc[(df['Hour_of_Day'] < 0) | (df['Hour_of_Day'] > 23), 'Hour_of_Day'] = np.nan
    df.loc[df['Tx_Count_Last_1H'] < 0, 'Tx_Count_Last_1H'] = np.nan
    
    return df

train_clean = clean_fraud_data(train_df, is_train=True)
test_clean = clean_fraud_data(test_df, is_train=False)

print(f"\nأبعاد بيانات التدريب بعد التنظيف: {train_clean.shape}")
print("توزيع الفئات (Is_Fraud):\n", train_clean['Is_Fraud'].value_counts())

# ------------------------------------------------------------------------------
# 3. التجهيز وتقسيم البيانات (Preprocessing & Stratified Split)
# ------------------------------------------------------------------------------
# استبعاد Transaction_ID من المدخلات
X = train_clean.drop(columns=['Transaction_ID', 'Is_Fraud'])
y = train_clean['Is_Fraud']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

num_features = [
    'Hour_of_Day', 'Amount_IQD', 'Distance_From_Home_km',
    'Tx_Count_Last_1H', 'Account_Age_Days', 'Is_Foreign_IP'
]
cat_features = ['City', 'Payment_Method', 'Merchant_Category', 'Device_Type']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, num_features),
    ('cat', categorical_transformer, cat_features)
])

# ------------------------------------------------------------------------------
# 4. بناء ومقارنة نماذج التصنيف (Modeling & Evaluation)
# ------------------------------------------------------------------------------
models = {
    'Logistic Regression (Balanced)': Pipeline([
        ('prep', preprocessor),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
    ]),
    'Random Forest (Balanced)': Pipeline([
        ('prep', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42))
    ]),
    'Extra Trees (Balanced)': Pipeline([
        ('prep', preprocessor),
        ('clf', ExtraTreesClassifier(n_estimators=200, class_weight='balanced', random_state=42))
    ]),
    'Gradient Boosting': Pipeline([
        ('prep', preprocessor),
        ('clf', GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42))
    ])
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, model in models.items():
    # تقييم على مجموعة التحقق (Validation Set)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]
    
    # تقييم بالتحقق المتقاطع (5-Fold Stratified CV)
    cv_scores = cross_validate(model, X, y, cv=skf, scoring=['f1', 'recall', 'precision', 'accuracy'])
    
    results.append({
        'Model': name,
        'Val_Accuracy': accuracy_score(y_val, y_pred),
        'Val_Precision': precision_score(y_val, y_pred),
        'Val_Recall': recall_score(y_val, y_pred),
        'Val_F1': f1_score(y_val, y_pred),
        'Val_ROC_AUC': roc_auc_score(y_val, y_prob),
        'CV_F1_Mean': cv_scores['test_f1'].mean()
    })
    
    print(f"\n==================== {name} ====================")
    print(classification_report(y_val, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))

results_df = pd.DataFrame(results)
print("\nجدول مقارنة النماذج:\n", results_df.to_string(index=False))

# ------------------------------------------------------------------------------
# 5. التدريب النهائي وتوليد ملف التوقعات وحفظ النموذج
# ------------------------------------------------------------------------------
best_model = models['Logistic Regression (Balanced)']
best_model.fit(X, y)

# حفظ النموذج للاستخدام في تطبيق Streamlit
joblib.dump(best_model, 'fraud_detection_model.joblib')

# التوقع على ملف الاختبار وتصدير submission_track2.csv
X_test = test_clean.drop(columns=['Transaction_ID'])
test_predictions = best_model.predict(X_test)

submission = pd.DataFrame({
    'Transaction_ID': test_clean['Transaction_ID'],
    'Is_Fraud': test_predictions.astype(int)
})
submission.to_csv('submission_track2.csv', index=False)
print("\nتم حفظ ملف submission_track2.csv بنجاح! عدد حالات الاحتيال المتوقعة:", submission['Is_Fraud'].sum())