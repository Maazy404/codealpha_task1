import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import joblib
import os
import json

def train_models(X_train, y_train):
    """
    Train multiple classification models
    """
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42)
    }
    
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        print(f"{name} training complete!")
    
    # Save the best model (you can choose based on performance)
    # For now, we'll save Random Forest as default
    if not os.path.exists('models'):
        os.makedirs('models')
    
    joblib.dump(trained_models['Random Forest'], 'models/best_model.joblib')
    print("\nModel saved to 'models/best_model.joblib'")
    
    return trained_models

def save_model_metadata(model, feature_names, model_name='Random Forest'):
    """
    Save model metadata for future use
    """
    metadata = {
        'model_name': model_name,
        'features': feature_names,
        'model_type': type(model).__name__
    }
    
    with open('models/model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print("Model metadata saved!")