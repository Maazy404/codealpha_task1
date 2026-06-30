import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

def load_and_preprocess_data(file_path='data/credit_data.csv'):
    """
    Load and preprocess the credit scoring dataset
    """
    # Load data
    df = pd.read_csv(file_path)
    
    # Display basic info
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    # Separate features and target
    if 'credit_risk' in df.columns:
        X = df.drop('credit_risk', axis=1)
        y = df['credit_risk']
    else:
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
    
    # === NEW: Handle text columns ===
    # Find all text/object columns
    text_cols = X.select_dtypes(include=['object']).columns
    
    if len(text_cols) > 0:
        print(f"\n📝 Converting text columns to numbers: {list(text_cols)}")
        # Convert text to numbers using LabelEncoder
        for col in text_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            print(f"   ✓ Converted '{col}' to numbers")
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=X.columns)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print(f"Class distribution in training: {y_train.value_counts(normalize=True)}")
    
    return X_train, X_test, y_train, y_test, X.columns.tolist()

def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler