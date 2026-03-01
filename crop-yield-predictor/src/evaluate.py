# ============================================
# Phase 5: Advanced Evaluation & Improvements
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_data_and_model():
    """Load processed data and trained model"""
    df = pd.read_csv("data/processed/crop_yield_processed.csv")
    
    # Drop unnamed column if exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
    
    # Separate features and target
    X = df.drop('hg/ha_yield', axis=1)
    y = df['hg/ha_yield']
    
    # Load model and scaler
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    
    print("✅ Data and model loaded!")
    return X, y, model, scaler

def plot_feature_importance(model, feature_names):
    """Plot which features matter most"""
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("🌾 Feature Importance - What Affects Crop Yield Most?", 
              fontsize=14, fontweight='bold')
    plt.bar(range(len(importances)), 
            importances[indices], 
            color='green', alpha=0.7)
    plt.xticks(range(len(importances)), 
               [feature_names[i] for i in indices], 
               rotation=45, ha='right')
    plt.ylabel("Importance Score")
    plt.tight_layout()
    plt.savefig("models/feature_importance.png")
    plt.show()
    print("✅ Feature importance plot saved!")
    
    # Print importance scores
    print("\n📊 Feature Importance Ranking:")
    for i in indices:
        print(f"   {feature_names[i]}: {importances[i]:.4f}")

def cross_validation(model, X, y, scaler):
    """Run cross validation for reliable accuracy"""
    
    print("\n🔄 Running 5-Fold Cross Validation...")
    X_scaled = scaler.transform(X)
    
    cv_scores = cross_val_score(
        model, X_scaled, y, 
        cv=5, scoring='r2'
    )
    
    print(f"✅ CV Scores: {cv_scores}")
    print(f"✅ Mean R²: {cv_scores.mean():.4f}")
    print(f"✅ Std Dev: {cv_scores.std():.4f}")
    print(f"✅ This means model is reliable with ±{cv_scores.std():.4f} variance")
    
    return cv_scores

def hyperparameter_tuning(X, y, scaler):
    """Try different parameters to improve model"""
    
    print("\n⚙️ Running Hyperparameter Tuning...")
    
    X_scaled = scaler.transform(X)
    
    # Try different combinations manually
    params = [
        {'n_estimators': 50,  'max_depth': 10},
        {'n_estimators': 100, 'max_depth': 15},
        {'n_estimators': 200, 'max_depth': 20},
        {'n_estimators': 100, 'max_depth': None},
    ]
    
    best_score = 0
    best_params = None
    
    for p in params:
        model = RandomForestRegressor(
            n_estimators=p['n_estimators'],
            max_depth=p['max_depth'],
            random_state=42
        )
        scores = cross_val_score(model, X_scaled, y, cv=3, scoring='r2')
        mean_score = scores.mean()
        print(f"   Params: {p} → R²: {mean_score:.4f}")
        
        if mean_score > best_score:
            best_score = mean_score
            best_params = p
    
    print(f"\n🏆 Best Parameters: {best_params}")
    print(f"🏆 Best R² Score: {best_score:.4f}")
    
    # Train final model with best params
    final_model = RandomForestRegressor(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'],
        random_state=42
    )
    final_model.fit(X_scaled, y)
    joblib.dump(final_model, 'models/best_model.pkl')
    print("✅ Optimized model saved!")
    
    return final_model, best_params

# --- Run everything ---
if __name__ == "__main__":
    
    # Load data and model
    X, y, model, scaler = load_data_and_model()
    
    # 1. Feature Importance
    print("\n📊 Step 1: Feature Importance")
    plot_feature_importance(model, X.columns.tolist())
    
    # 2. Cross Validation
    print("\n🔄 Step 2: Cross Validation")
    cross_validation(model, X, y, scaler)
    
    # 3. Hyperparameter Tuning
    print("\n⚙️ Step 3: Hyperparameter Tuning")
    final_model, best_params = hyperparameter_tuning(X, y, scaler)
    
    print("\n🎉 Phase 5 Complete! Your model is now optimized!")