import sys
import os
import time

# Add src to path so Python can find the modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import load_and_preprocess_data, scale_features
from model_training import train_models, save_model_metadata
from model_evaluation import evaluate_model, compare_models
from prediction import predict_credit_risk

def main():
    # Start timing
    start_time = time.time()
    
    print("="*60)
    print("CREDIT SCORING MODEL - CodeAlpha Task 1")
    print("="*60)
    print("\nThis program will:")
    print("1. Load and preprocess your credit data")
    print("2. Train multiple ML models")
    print("3. Evaluate and compare their performance")
    print("4. Save the best model for future predictions")
    print("="*60)
    
    try:
        # Step 1: Load and preprocess data
        print("\n[1/5] Loading and preprocessing data...")
        print("-" * 40)
        X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data('data/credit_data.csv')
        print(f"✓ Data loaded successfully!")
        print(f"  - Training samples: {X_train.shape[0]}")
        print(f"  - Test samples: {X_test.shape[0]}")
        print(f"  - Features: {len(feature_names)}")
        
        # Step 2: Scale features
        print("\n[2/5] Scaling features...")
        print("-" * 40)
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        print("✓ Features scaled successfully!")
        
        # Step 3: Train models
        print("\n[3/5] Training models...")
        print("-" * 40)
        print("Training 4 different models (this may take a moment)...")
        trained_models = train_models(X_train_scaled, y_train)
        print(f"✓ All {len(trained_models)} models trained successfully!")
        
        # Step 4: Evaluate models
        print("\n[4/5] Evaluating models...")
        print("-" * 40)
        print("Comparing model performance...")
        model_comparison = compare_models(trained_models, X_test_scaled, y_test)
        
        # Find the best model
        best_model_name = model_comparison.iloc[0]['Model']
        best_model = trained_models[best_model_name]
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   - Accuracy: {model_comparison.iloc[0]['Accuracy']:.4f}")
        print(f"   - F1-Score: {model_comparison.iloc[0]['F1-Score']:.4f}")
        
        # Step 5: Save best model
        print("\n[5/5] Saving best model...")
        print("-" * 40)
        save_model_metadata(best_model, feature_names, best_model_name)
        print("✓ Model saved successfully to 'models/' folder!")
        
        # Calculate total time
        elapsed_time = time.time() - start_time
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print(f"⏱️  Total execution time: {elapsed_time:.2f} seconds")
        print(f"📁 Model saved at: models/best_model.joblib")
        print(f"📊 Visualizations saved as PNG files")
        
        # Show example prediction
        print("\n" + "="*60)
        print("EXAMPLE PREDICTION")
        print("="*60)
        
        # Example person 1 - Good credit candidate
        print("\nExample 1: Good Credit Candidate")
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
        
        result1 = predict_credit_risk(good_candidate)
        print(f"  Age: 35, Income: $85,000, Credit Score: 750")
        print(f"  → {result1['credit_risk']} (Confidence: {result1.get('confidence', 'N/A')})")
        
        # Example 2 - Bad credit candidate
        print("\nExample 2: Poor Credit Candidate")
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
        
        result2 = predict_credit_risk(bad_candidate)
        print(f"  Age: 28, Income: $25,000, Credit Score: 450")
        print(f"  → {result2['credit_risk']} (Confidence: {result2.get('confidence', 'N/A')})")
        
        print("\n" + "="*60)
        print("NEXT STEPS:")
        print("1. Check the generated PNG files for visualizations")
        print("2. Use prediction.py to make predictions on new data")
        print("3. Upload all code to GitHub as CodeAlpha_CreditScoring")
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease make sure:")
        print("1. You have a 'data/' folder in your project directory")
        print("2. Your dataset is named 'credit_data.csv'")
        print("3. The CSV file exists in the 'data/' folder")
        print("\nIf you don't have a dataset, run this to create a sample:")
        print("""
import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 1000

data = {
    'age': np.random.randint(18, 70, n_samples),
    'income': np.random.randint(20000, 150000, n_samples),
    'employment_years': np.random.randint(0, 40, n_samples),
    'debt_to_income_ratio': np.random.uniform(0, 0.5, n_samples),
    'num_credit_lines': np.random.randint(1, 10, n_samples),
    'late_payments': np.random.randint(0, 5, n_samples),
    'credit_utilization': np.random.uniform(0, 1, n_samples),
    'loan_amount': np.random.randint(1000, 50000, n_samples),
    'credit_score': np.random.randint(300, 850, n_samples)
}

df = pd.DataFrame(data)
df['credit_risk'] = ((df['income'] > 50000) & 
                     (df['debt_to_income_ratio'] < 0.3) & 
                     (df['late_payments'] < 2) & 
                     (df['credit_score'] > 600)).astype(int)

df.to_csv('data/credit_data.csv', index=False)
print("Sample dataset created at data/credit_data.csv")
        """)
        
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        print("\nTry running with the sample dataset first.")

if __name__ == "__main__":
    main()