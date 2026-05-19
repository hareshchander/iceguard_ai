import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_generator import generate_data
import utils

def train_pipeline():
    # 1. Load Data
    data_path = os.path.join(os.path.dirname(__file__), "anchor_ice_data.csv")
    if not os.path.exists(data_path):
        print("Data not found, generating...")
        df = generate_data()
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
    
    # 2. Prepare Features and Target
    X = df.drop('anchor_ice_risk', axis=1)
    y = df['anchor_ice_risk']
    
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Model Selection & Training
    print("Training XGBoost Model...")
    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    # 5. Evaluation
    y_pred = model.predict(X_test)
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred)
    }
    
    print("\n--- Model Evaluation ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    
    print("\nClassification Report:")
    print(utils.get_classification_report_df(y_test, y_pred))
    
    # 6. Save Model
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")
    
    return model, X_test, y_test

if __name__ == "__main__":
    train_pipeline()
