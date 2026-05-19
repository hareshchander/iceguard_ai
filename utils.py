import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    return fig

def plot_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        # Fallback for models without feature_importances_ (e.g. some linear models)
        return None
        
    indices = np.argsort(importances)[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], ax=ax, palette='viridis')
    ax.set_title('Feature Importance')
    ax.set_xlabel('Relative Importance')
    return fig

def get_classification_report_df(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True)
    return pd.DataFrame(report).transpose()

def plot_feature_distribution(df, feature):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(data=df, x=feature, hue='anchor_ice_risk', kde=True, ax=ax, palette='coolwarm')
    ax.set_title(f'Distribution of {feature.replace("_", " ").title()} by Risk Class')
    return fig
