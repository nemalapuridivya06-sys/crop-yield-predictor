# ============================================
# Phase 3: Feature Engineering & Model Training
# ============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

def load_processed_data(filepath):
    """Load the cleaned dataset"""
    df = pd.read_csv(filepath)
    print(f"✅ Processed data loaded! Shape: {df.shape}")
    return df

def prepare_features(df):
    """Separate features (X) and target (y)"""
    
    # Drop unnamed index column if exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
    
    # Target variable
    X = df.drop('hg/ha_yield', axis=1)
    y = df['hg/ha_yield']
    
    print(f"✅ Features shape: {X.shape}")
    print(f"✅ Target shape: {y.shape}")
    print(f"✅ Feature columns: {X.columns.tolist()}")
    
    return X, y

def split_data(X, y):
    """Split into train and test sets"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"✅ Training set: {X_train.shape}")
    print(f"✅ Testing set: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def scale_features(X_train, X_test):
    """Scale features using StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✅ Features scaled successfully!")
    
    # Save scaler for later use in app
    joblib.dump(scaler, 'models/scaler.pkl')
    print("✅ Scaler saved!")
    
    return X_train_scaled, X_test_scaled

def evaluate_model(model_name, y_test, y_pred):
    """Print evaluation metrics"""
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📊 {model_name} Results:")
    print(f"   MAE  (Mean Absolute Error) : {mae:,.2f}")
    print(f"   RMSE (Root Mean Sq Error)  : {rmse:,.2f}")
    print(f"   R²   (Accuracy Score)      : {r2:.4f}")
    
    return {'model': model_name, 'MAE': mae, 'RMSE': rmse, 'R2': r2}

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple ML models and compare"""
    
    results = []
    
    # --- Model 1: Linear Regression ---
    print("\n🔄 Training Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    results.append(evaluate_model("Linear Regression", y_test, y_pred_lr))
    
    # --- Model 2: Random Forest ---
    print("\n🔄 Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    results.append(evaluate_model("Random Forest", y_test, y_pred_rf))
    
    # --- Model 3: Gradient Boosting ---
    print("\n🔄 Training Gradient Boosting...")
    gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    results.append(evaluate_model("Gradient Boosting", y_test, y_pred_gb))
    
    return lr, rf, gb, results

def save_best_model(rf, gb, results):
    """Save the best performing model"""
    
    # Find best model by R2 score
    best = max(results, key=lambda x: x['R2'])
    print(f"\n🏆 Best Model: {best['model']} with R² = {best['R2']:.4f}")
    
    # Save best model
    if best['model'] == 'Random Forest':
        joblib.dump(rf, 'models/best_model.pkl')
    else:
        joblib.dump(gb, 'models/best_model.pkl')
    
    print("✅ Best model saved to models/best_model.pkl")

# --- Run everything ---
if __name__ == "__main__":
    
    # Load data
    df = load_processed_data("data/processed/crop_yield_processed.csv")
    
    # Prepare features
    X, y = prepare_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Scale features
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    
    # Train all models
    lr, rf, gb, results = train_models(
        X_train_scaled, X_test_scaled, y_train, y_test
    )
    
    # Save best model
    save_best_model(rf, gb, results)
    
    print("\n🎉 Phase 3 Complete! All models trained and evaluated!")