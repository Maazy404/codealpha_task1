import pandas as pd
import numpy as np
import joblib
import json
import os

def predict_credit_risk(input_data, model_path='models/best_model.joblib'):
    """
    Make predictions using the trained model
    """
    # Check if model exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please run main.py first to train the model.")
    
    # Load model
    model = joblib.load(model_path)
    
    # Load metadata
    metadata_path = 'models/model_metadata.json'
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found at {metadata_path}. Please run main.py first.")
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Ensure input has correct features
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    else:
        input_df = pd.DataFrame(input_data)
    
    # Make sure features match
    expected_features = metadata['features']
    for feature in expected_features:
        if feature not in input_df.columns:
            raise ValueError(f"Missing feature: {feature}")
    
    # Reorder columns to match training
    input_df = input_df[expected_features]
    
    # Make prediction
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Interpret results
    results = {
        'prediction': int(prediction[0]),
        'credit_risk': 'Good Credit' if prediction[0] == 1 else 'Bad Credit'
    }
    
    if probability is not None:
        results['probability'] = float(probability[0])
        results['confidence'] = f"{probability[0] * 100:.2f}%"
    
    return results

def predict_bulk(data_file, model_path='models/best_model.joblib'):
    """
    Make predictions for multiple records from a CSV file
    """
    # Load data
    df = pd.read_csv(data_file)
    
    # Make predictions for each row
    results = []
    for idx, row in df.iterrows():
        input_dict = row.to_dict()
        try:
            result = predict_credit_risk(input_dict, model_path)
            results.append(result)
        except Exception as e:
            print(f"Error predicting row {idx}: {e}")
            results.append(None)
    
    # Add predictions to dataframe
    df['prediction'] = [r['prediction'] if r else None for r in results]
    df['credit_risk'] = [r['credit_risk'] if r else None for r in results]
    df['confidence'] = [r.get('confidence', 'N/A') if r else None for r in results]
    
    return df

# Example usage when run directly
if __name__ == "__main__":
    print("="*60)
    print("CREDIT RISK PREDICTION - Demo")
    print("="*60)
    
    # Example 1: Good candidate
    print("\nExample 1: Testing a good credit candidate")
    good_candidate = {
        'age': 35,
        'income': 85000,
        'employment_years': 10,
        'debt_to_income_ratio': 0.20,
        'num_credit_lines': 4,
        'late_payments': 0,
        'credit_utilization': 0.25,
        'loan_amount': 15000,
        'credit_score': 750
    }
    
    try:
        result = predict_credit_risk(good_candidate)
        print(f"Result: {result['credit_risk']}")
        print(f"Confidence: {result.get('confidence', 'N/A')}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run main.py first to train the model.")
    
    # Example 2: Bad candidate
    print("\nExample 2: Testing a poor credit candidate")
    bad_candidate = {
        'age': 28,
        'income': 25000,
        'employment_years': 1,
        'debt_to_income_ratio': 0.45,
        'num_credit_lines': 6,
        'late_payments': 4,
        'credit_utilization': 0.85,
        'loan_amount': 35000,
        'credit_score': 450
    }
    
    try:
        result = predict_credit_risk(bad_candidate)
        print(f"Result: {result['credit_risk']}")
        print(f"Confidence: {result.get('confidence', 'N/A')}")
    except FileNotFoundError as e:
        print(f"Error: {e}")