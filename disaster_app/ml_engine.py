import os
import json
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models_saved')
os.makedirs(MODELS_DIR, exist_ok=True)

ALGORITHMS = {
    'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'svm': SVC(probability=True, random_state=42),
    'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'decision_tree': DecisionTreeClassifier(random_state=42),
    'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
}

FEATURE_COLS = {
    'flood': ['rainfall_mm', 'river_level_m', 'humidity_percent',
              'temperature_c', 'soil_moisture_percent', 'wind_speed_kmh'],
    'earthquake': ['magnitude', 'depth_km', 'latitude', 'longitude',
                   'buildings_affected', 'casualties'],
    'wildfire': ['temperature_c', 'humidity_percent', 'wind_speed_kmh',
                 'vegetation_index', 'burned_area_hectares'],
}
TARGET_COL = {
    'flood': 'flood_occurrence',
    'earthquake': 'damage_level',
    'wildfire': 'wildfire_risk',
}
CSV_FILE = {
    'flood': 'flood_data.csv',
    'earthquake': 'earthquake_data.csv',
    'wildfire': 'wildfire_data.csv',
}


def load_dataset(disaster_type):
    path = os.path.join(DATASET_DIR, CSV_FILE[disaster_type])
    df = pd.read_csv(path)
    features = FEATURE_COLS[disaster_type]
    target = TARGET_COL[disaster_type]
    X = df[features].values
    y = df[target].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y.astype(str))
    classes = list(le.classes_)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_enc, classes, features, scaler, le


def train_model(disaster_type, algorithm_name):
    X, y, classes, features, scaler, le = load_dataset(disaster_type)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = ALGORITHMS[algorithm_name]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
    rec = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Feature importance
    feat_imp = {}
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feat_imp = dict(zip(features, [round(float(v), 4) for v in importances]))
    elif hasattr(model, 'coef_'):
        coef = np.abs(model.coef_).mean(axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_[0])
        feat_imp = dict(zip(features, [round(float(v), 4) for v in coef]))

    # Save model + scaler + label encoder
    model_path = os.path.join(MODELS_DIR, f'{disaster_type}_{algorithm_name}.pkl')
    joblib.dump({'model': model, 'scaler': scaler, 'le': le, 'features': features,
                 'classes': classes}, model_path)

    return {
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1_score': f1,
        'confusion_matrix': cm, 'feature_importance': feat_imp, 'classes': classes,
    }


def predict(disaster_type, algorithm_name, input_dict):
    model_path = os.path.join(MODELS_DIR, f'{disaster_type}_{algorithm_name}.pkl')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not trained yet: {disaster_type} / {algorithm_name}")

    bundle = joblib.load(model_path)
    model = bundle['model']
    scaler = bundle['scaler']
    le = bundle['le']
    features = bundle['features']

    X = np.array([[float(input_dict.get(f, 0)) for f in features]])
    X_scaled = scaler.transform(X)
    pred_enc = model.predict(X_scaled)[0]
    prediction = le.inverse_transform([pred_enc])[0]

    probas = {}
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X_scaled)[0]
        probas = {le.classes_[i]: round(float(p) * 100, 1) for i, p in enumerate(proba)}
        confidence = float(max(proba)) * 100
    else:
        confidence = 100.0

    return prediction, confidence, probas


def get_dataset_stats(disaster_type):
    path = os.path.join(DATASET_DIR, CSV_FILE[disaster_type])
    df = pd.read_csv(path)
    target = TARGET_COL[disaster_type]
    features = FEATURE_COLS[disaster_type]

    class_dist = df[target].value_counts().to_dict()
    class_dist = {str(k): int(v) for k, v in class_dist.items()}

    numeric_stats = {}
    for col in features:
        numeric_stats[col] = {
            'mean': round(float(df[col].mean()), 2),
            'std': round(float(df[col].std()), 2),
            'min': round(float(df[col].min()), 2),
            'max': round(float(df[col].max()), 2),
        }

    return {
        'total_rows': len(df),
        'class_distribution': class_dist,
        'numeric_stats': numeric_stats,
        'features': features,
        'target': target,
    }
