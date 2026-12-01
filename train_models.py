"""Train and evaluate the IoTES models on the encryption dataset.

Usage: python train_models.py [path to iotes_encryption_dataset.csv]

The script writes its result files (classification, regression, grouped split,
device hold-out, duration split, and confusion pairs) to the results folder.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, explained_variance_score, f1_score,
                             matthews_corrcoef, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings('ignore')
SEED = 42
DATA = sys.argv[1] if len(sys.argv) > 1 else 'iotes_encryption_dataset.csv'
OUT = 'results'
os.makedirs(OUT, exist_ok=True)

DEVICE_CAT = ['DEVICE', 'CPU MODEL NAME', 'CPU ARCHITECTURE']
DEVICE_NUM = ['TOTAL_CPU_MAX (MHZ)', 'CPU COUNT']
PARAM_NUM = ['KEY SIZE', 'BLOCK SIZE', 'MESSAGE SIZE']
RESOURCES = ['DURATION (SEC)', 'CPU%', 'MEM USAGE (%)', 'PERFORMANCE']

df = pd.read_csv(DATA, encoding='latin1')


def encode(frame, categorical, numeric):
    onehot = pd.get_dummies(frame[categorical]).astype(float)
    scaled = pd.DataFrame(MinMaxScaler().fit_transform(frame[numeric]), columns=numeric, index=frame.index)
    return pd.concat([onehot, scaled], axis=1)


# ---------------------------------------------------------------- classification model
X = encode(df, DEVICE_CAT + ['FUNCTIONALITY'], DEVICE_NUM + PARAM_NUM + RESOURCES)
labels = LabelEncoder().fit(df['ALGORITHM'])
y = labels.transform(df['ALGORITHM'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def classifiers():
    return {
        'Logistic regression': LogisticRegression(max_iter=1000),
        'Decision tree': DecisionTreeClassifier(random_state=SEED),
        'Random forest': RandomForestClassifier(random_state=SEED),
        'Gradient boosting': GradientBoostingClassifier(random_state=SEED),
        'XGBoost': XGBClassifier(random_state=SEED),
    }


def class_metrics(y_true, y_pred):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Balanced accuracy': balanced_accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'Recall': recall_score(y_true, y_pred, average='macro'),
        'F1': f1_score(y_true, y_pred, average='macro'),
        'MCC': matthews_corrcoef(y_true, y_pred),
        'Kappa': cohen_kappa_score(y_true, y_pred),
    }


# stricter split: all repetitions of one configuration stay on the same side
groups = df[['DEVICE', 'ALGORITHM', 'KEY SIZE', 'MESSAGE SIZE']].astype(str).agg('|'.join, axis=1)
g_train, g_test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))

rows = []
fitted = {}
for name, model in classifiers().items():
    model.fit(X_train, y_train)
    fitted[name] = model
    for part, (A, b) in {'Train': (X_train, y_train), 'Test': (X_test, y_test)}.items():
        for metric, value in class_metrics(b, model.predict(A)).items():
            rows.append({'Model': name, 'Split': part, 'Metric': metric, 'Value': value})
    cv = cross_val_score(classifiers()[name], X_train, y_train, scoring='accuracy',
                         cv=StratifiedKFold(4, shuffle=True, random_state=SEED))
    rows.append({'Model': name, 'Split': 'CV', 'Metric': 'Accuracy mean', 'Value': cv.mean()})
    rows.append({'Model': name, 'Split': 'CV', 'Metric': 'Accuracy std', 'Value': cv.std()})
    grouped = classifiers()[name].fit(X.iloc[g_train], y[g_train])
    rows.append({'Model': name, 'Split': 'Grouped test', 'Metric': 'Accuracy',
                 'Value': accuracy_score(y[g_test], grouped.predict(X.iloc[g_test]))})
    print(name, 'done', flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'classification_results.csv'), index=False)

cm = confusion_matrix(y_test, fitted['Gradient boosting'].predict(X_test), normalize='true')
pairs = [{'True': labels.classes_[i], 'Predicted': labels.classes_[j], 'Share': cm[i, j]}
         for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
pd.DataFrame(pairs).sort_values('Share', ascending=False).to_csv(os.path.join(OUT, 'confusion_pairs.csv'), index=False)

# ---------------------------------------------------------------- resource prediction models
Xr = encode(df, DEVICE_CAT + ['TYPE', 'ALGORITHM', 'FUNCTIONALITY', 'CIPHER TYPE'], DEVICE_NUM + PARAM_NUM)
targets = df[RESOURCES].copy()
for col in ['CPU%', 'MEM USAGE (%)', 'PERFORMANCE']:
    targets[col] = MinMaxScaler().fit_transform(targets[[col]]).ravel()
idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=y)


def regressors():
    return {
        'Lasso': Lasso(),
        'SVR': SVR(),
        'Decision tree': DecisionTreeRegressor(random_state=SEED),
        'Random forest': RandomForestRegressor(random_state=SEED),
        'Gradient boosting': GradientBoostingRegressor(random_state=SEED),
        'XGBoost': XGBRegressor(random_state=SEED),
    }


def reg_metrics(y_true, y_pred):
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mean_squared_error(y_true, y_pred),
        'RMSE': mean_squared_error(y_true, y_pred) ** 0.5,
        'R2': r2_score(y_true, y_pred),
        'Explained variance': explained_variance_score(y_true, y_pred),
    }


rows = []
for target in RESOURCES:
    t = targets[target].values
    for name, model in regressors().items():
        model.fit(Xr.iloc[idx_train], t[idx_train])
        for part, idx in {'Train': idx_train, 'Test': idx_test}.items():
            for metric, value in reg_metrics(t[idx], model.predict(Xr.iloc[idx])).items():
                rows.append({'Target': target, 'Model': name, 'Split': part, 'Metric': metric, 'Value': value})
    print(target, 'done', flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'regression_results.csv'), index=False)

# grouped split: all repetitions of one configuration stay on the same side
tree_models = ['Decision tree', 'Random forest', 'Gradient boosting', 'XGBoost']
rows = []
for target in RESOURCES:
    t = targets[target].values
    for name in tree_models:
        model = regressors()[name].fit(Xr.iloc[g_train], t[g_train])
        for metric, value in reg_metrics(t[g_test], model.predict(Xr.iloc[g_test])).items():
            rows.append({'Target': target, 'Model': name, 'Split': 'Grouped test', 'Metric': metric, 'Value': value})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'regression_grouped_results.csv'), index=False)

# device hold-out: train on two devices and test on the third, without the device name as a feature
Xd = encode(df, ['CPU MODEL NAME', 'CPU ARCHITECTURE', 'TYPE', 'ALGORITHM', 'FUNCTIONALITY', 'CIPHER TYPE'],
            DEVICE_NUM + PARAM_NUM)
rows = []
for device in df['DEVICE'].unique():
    tr = np.where(df['DEVICE'] != device)[0]
    te = np.where(df['DEVICE'] == device)[0]
    for target in RESOURCES:
        t = targets[target].values
        for name in ['Gradient boosting', 'XGBoost']:
            model = regressors()[name].fit(Xd.iloc[tr], t[tr])
            for metric, value in reg_metrics(t[te], model.predict(Xd.iloc[te])).items():
                rows.append({'Held-out device': device, 'Target': target, 'Model': name, 'Metric': metric, 'Value': value})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'regression_device_holdout_results.csv'), index=False)
print('grouped and device hold-out done', flush=True)

# ---------------------------------------------------------------- low and high duration models
THRESHOLD = 0.5
duration = df['DURATION (SEC)'].values
is_high = (duration > THRESHOLD).astype(int)
rows = []
gate = GradientBoostingClassifier(random_state=SEED).fit(Xr.iloc[idx_train], is_high[idx_train])
for part, idx in {'Train': idx_train, 'Test': idx_test}.items():
    rows.append({'Model': 'Duration class', 'Split': part, 'Metric': 'Accuracy',
                 'Value': accuracy_score(is_high[idx], gate.predict(Xr.iloc[idx]))})
for label, flag in {'Low duration': 0, 'High duration': 1}.items():
    tr = idx_train[is_high[idx_train] == flag]
    te = idx_test[is_high[idx_test] == flag]
    model = GradientBoostingRegressor(random_state=SEED).fit(Xr.iloc[tr], duration[tr])
    for part, idx in {'Train': tr, 'Test': te}.items():
        for metric, value in reg_metrics(duration[idx], model.predict(Xr.iloc[idx])).items():
            rows.append({'Model': label, 'Split': part, 'Metric': metric, 'Value': value})
    rows.append({'Model': label, 'Split': 'Train', 'Metric': 'Samples', 'Value': len(tr)})
    rows.append({'Model': label, 'Split': 'Test', 'Metric': 'Samples', 'Value': len(te)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'duration_split_results.csv'), index=False)
print('finished')
