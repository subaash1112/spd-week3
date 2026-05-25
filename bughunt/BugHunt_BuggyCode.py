"""
Customer Churn Prediction Pipeline
==================================

This ML pipeline predicts customer churn for a telecommunications company.
It includes data preprocessing, feature engineering, model training,
and an API endpoint for serving predictions.

NOTE TO INSTRUCTOR: This file contains 12 intentional bugs for the Bug Hunt activity.
Comments marked with [BUG #X] indicate bug locations - remove these comments before
distributing to students.

Bug Categories:
- Data Leakage (3 bugs)
- Feature Engineering (2 bugs)
- Model Training (2 bugs)
- API/Deployment (2 bugs)
- Testing (2 bugs)
- Logging/Monitoring (1 bug)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import logging
# FastAPI is used for the API section (see below)
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

def load_and_preprocess_data(filepath):
    """Load customer data and perform initial preprocessing."""

    logger.info("Loading data from %s", filepath)
    df = pd.read_csv(filepath)

    # Handle missing values
    # [BUG #1 - DATA LEAKAGE: Filling missing values with mean of ENTIRE dataset
    # including test data. Should fit on train only and transform both.]
    df['monthly_charges'].fillna(df['monthly_charges'].mean(), inplace=True)
    df['total_charges'].fillna(df['total_charges'].median(), inplace=True)
    df['tenure'].fillna(0, inplace=True)

    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['gender', 'contract_type', 'payment_method', 'internet_service']

    for col in categorical_cols:
        le = LabelEncoder()
        # [BUG #2 - DATA LEAKAGE: Fitting encoder on entire dataset before split]
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    return df, label_encoders


def create_features(df):
    """Engineer features for churn prediction."""

    # Create interaction features
    df['charge_per_month'] = df['total_charges'] / df['tenure']
    # [BUG #3 - FEATURE ENGINEERING: Division by zero when tenure is 0]

    # Create tenure buckets
    df['tenure_bucket'] = pd.cut(df['tenure'],
                                  bins=[0, 12, 24, 48, 72, 100],
                                  labels=[1, 2, 3, 4, 5])
    # [BUG #4 - FEATURE ENGINEERING: NaN values created for tenure > 100 months]

    # Customer value score
    df['customer_value'] = (df['monthly_charges'] * df['tenure']) / 100

    # Service count feature
    service_cols = ['phone_service', 'internet_service', 'streaming_tv', 'streaming_movies']
    df['total_services'] = df[service_cols].sum(axis=1)

    return df


# =============================================================================
# MODEL TRAINING
# =============================================================================

def prepare_training_data(df):
    """Prepare features and target for model training."""

    feature_cols = [
        'tenure', 'monthly_charges', 'total_charges', 'charge_per_month',
        'tenure_bucket', 'customer_value', 'total_services',
        'gender', 'contract_type', 'payment_method', 'internet_service'
    ]

    X = df[feature_cols].copy()
    y = df['churn'].copy()

    # Handle any remaining NaN values
    X = X.fillna(0)

    return X, y


def train_model(X, y):
    """Train the churn prediction model."""

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    # [BUG #5 - DATA LEAKAGE: Fitting scaler on test data too via fit_transform on X_test]
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.fit_transform(X_test)  # Should be transform() only!

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_scaled, y_train)

    # Evaluate model
    # [BUG #6 - MODEL TRAINING: Only using accuracy metric for imbalanced classification]
    # Should also track precision, recall, F1, AUC-ROC
    train_predictions = model.predict(X_train_scaled)
    test_predictions = model.predict(X_test_scaled)

    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)

    logger.info("Train Accuracy: %.4f", train_accuracy)
    logger.info("Test Accuracy: %.4f", test_accuracy)

    # [BUG #7 - MODEL TRAINING: No cross-validation performed]
    # Single train/test split doesn't give reliable performance estimate

    return model, scaler


def save_model(model, scaler, model_path='model.pkl', scaler_path='scaler.pkl'):
    """Save trained model and scaler to disk."""

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

    logger.info("Model saved to %s", model_path)
    logger.info("Scaler saved to %s", scaler_path)


# =============================================================================
# API ENDPOINT (FastAPI)
# =============================================================================

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load model at startup (no lifespan pattern — loaded at module level)
try:
    with open('model.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        loaded_scaler = pickle.load(f)
except FileNotFoundError:
    loaded_model = None
    loaded_scaler = None


# [BUG #8 - API: No input validation — raw dict access with no Pydantic model]
@app.post('/predict')
async def predict(data: dict):
    """Endpoint to predict customer churn."""

    # No Pydantic validation model — raw dict keys will KeyError on bad input
    features = [
        data['tenure'],
        data['monthly_charges'],
        data['total_charges'],
        data['total_charges'] / data['tenure'],  # charge_per_month - can divide by zero!
        data['tenure_bucket'],
        (data['monthly_charges'] * data['tenure']) / 100,  # customer_value
        data['total_services'],
        data['gender'],
        data['contract_type'],
        data['payment_method'],
        data['internet_service']
    ]

    # Scale and predict
    features_array = np.array(features).reshape(1, -1)
    features_scaled = loaded_scaler.transform(features_array)
    prediction = loaded_model.predict(features_scaled)
    probability = loaded_model.predict_proba(features_scaled)

    # [BUG #9 - API: Response returns non-serializable numpy types and datetime]
    # prediction[0] is numpy.int64, probability is numpy array — not JSON serializable
    return {
        'prediction': prediction[0],
        'churn_probability': probability[0][1],
        'timestamp': datetime.now()  # datetime not JSON serializable without encoder
    }


@app.get('/health')
def health():
    """Health check endpoint."""
    return {'status': 'healthy'}


# =============================================================================
# TESTING
# =============================================================================

def test_model_predictions():
    """Basic test for model predictions."""

    # [BUG #10 - TESTING: Test uses hardcoded values without assertions on expected behavior]
    # No edge case testing, no validation of prediction ranges

    test_input = np.array([[24, 50.0, 1200.0, 50.0, 2, 12.0, 3, 1, 1, 2, 1]])

    if loaded_model is not None:
        scaled_input = loaded_scaler.transform(test_input)
        prediction = loaded_model.predict(scaled_input)
        print(f"Test prediction: {prediction}")
        # No assert statements!
        # No test for invalid inputs!
        # No test for boundary conditions!


def test_feature_engineering():
    """Test feature engineering functions."""

    # [BUG #11 - TESTING: Empty test function - no actual tests implemented]
    pass


# =============================================================================
# MONITORING (INCOMPLETE)
# =============================================================================

# [BUG #12 - LOGGING/MONITORING: No prediction logging or model monitoring]
# Missing:
# - Prediction request/response logging
# - Feature value distribution tracking
# - Prediction distribution monitoring (for drift detection)
# - Latency tracking
# - Error rate monitoring

def log_prediction(features, prediction, latency):
    """Log prediction for monitoring. NOT IMPLEMENTED."""
    # TODO: Implement prediction logging
    pass


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function."""

    # Load and preprocess data
    df, encoders = load_and_preprocess_data('customer_data.csv')

    # Create features
    df = create_features(df)

    # Prepare training data
    X, y = prepare_training_data(df)

    # Train model
    model, scaler = train_model(X, y)

    # Save model
    save_model(model, scaler)

    logger.info("Training pipeline completed successfully")


if __name__ == '__main__':
    main()
