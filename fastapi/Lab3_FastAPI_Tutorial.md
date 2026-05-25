# Lab 3: FastAPI Tutorial - Building Your First ML API

## Overview
In this lab, you will learn how to build a production-ready REST API for machine learning models using FastAPI. You will create endpoints for model inference, implement input validation, add documentation, and handle errors properly.

**Duration:** 90 minutes
**Prerequisites:** Python basics, basic understanding of HTTP/REST

---

## Part 1: FastAPI Setup and Basics

### 1.1 Installation

```bash
# Create virtual environment
python -m venv fastapi_lab
source fastapi_lab/bin/activate  # Windows: fastapi_lab\Scripts\activate

# Install dependencies
pip install fastapi uvicorn python-multipart pydantic scikit-learn joblib numpy pandas
```

### 1.2 Your First FastAPI Application

Create `main.py`:

```python
"""
Simple FastAPI application.
"""
from fastapi import FastAPI

# Create FastAPI instance
app = FastAPI(
    title="ML Model API",
    description="A simple API for ML model inference",
    version="1.0.0"
)


@app.get("/")
def root():
    """Root endpoint returning welcome message."""
    return {"message": "Welcome to the ML API!"}


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}
```

### 1.3 Run the Application

```bash
# Run with auto-reload for development
uvicorn main:app --reload --port 8000

# Access in browser:
# - http://localhost:8000 (root endpoint)
# - http://localhost:8000/docs (Swagger UI)
# - http://localhost:8000/redoc (ReDoc documentation)
```

### Exercise 1.1: Explore the API
1. Open http://localhost:8000/docs in your browser
2. Try executing the `/` and `/health` endpoints
3. Notice the automatic documentation generation

---

## Part 2: Request Validation with Pydantic

### 2.1 Creating Input/Output Models

```python
"""
Adding Pydantic models for request/response validation.
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field, validator
from typing import List, Optional
from enum import Enum


class ModelType(str, Enum):
    """Supported model types."""
    RANDOM_FOREST = "random_forest"
    LOGISTIC_REGRESSION = "logistic_regression"


class PredictionInput(BaseModel):
    """Input schema for prediction endpoint."""

    features: List[float] = Field(
        ...,
        description="List of feature values for prediction",
        min_items=1,
        max_items=100,
        example=[5.1, 3.5, 1.4, 0.2]
    )
    model_type: Optional[ModelType] = Field(
        default=ModelType.RANDOM_FOREST,
        description="Type of model to use for prediction"
    )

    @validator('features')
    def validate_features(cls, v):
        """Ensure all features are finite numbers."""
        import math
        for i, f in enumerate(v):
            if math.isnan(f) or math.isinf(f):
                raise ValueError(f"Feature at index {i} must be a finite number")
        return v

    class Config:
        schema_extra = {
            "example": {
                "features": [5.1, 3.5, 1.4, 0.2],
                "model_type": "random_forest"
            }
        }


class PredictionOutput(BaseModel):
    """Output schema for prediction endpoint."""

    prediction: int = Field(..., description="Predicted class label")
    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Prediction confidence"
    )
    model_type: str = Field(..., description="Model used for prediction")

    class Config:
        schema_extra = {
            "example": {
                "prediction": 0,
                "probability": 0.95,
                "model_type": "random_forest"
            }
        }


class BatchPredictionInput(BaseModel):
    """Input schema for batch predictions."""

    instances: List[List[float]] = Field(
        ...,
        description="List of feature vectors",
        min_items=1,
        max_items=1000
    )
    model_type: Optional[ModelType] = ModelType.RANDOM_FOREST


class BatchPredictionOutput(BaseModel):
    """Output schema for batch predictions."""

    predictions: List[int]
    probabilities: List[float]
    count: int
```

### 2.2 Implementing Endpoints with Validation

```python
"""
Endpoints with proper validation.
"""
from fastapi import FastAPI, HTTPException, status

app = FastAPI(title="ML Model API", version="1.0.0")


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    """
    Make a single prediction.

    - **features**: List of numerical features
    - **model_type**: Optional model type selection
    """
    # Validate feature count (assuming iris dataset with 4 features)
    expected_features = 4
    if len(input_data.features) != expected_features:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Expected {expected_features} features, got {len(input_data.features)}"
        )

    # TODO: Replace with actual model prediction
    prediction = 0
    probability = 0.95

    return PredictionOutput(
        prediction=prediction,
        probability=probability,
        model_type=input_data.model_type.value
    )


@app.post("/predict/batch", response_model=BatchPredictionOutput)
def predict_batch(input_data: BatchPredictionInput):
    """
    Make batch predictions.

    - **instances**: List of feature vectors
    - **model_type**: Optional model type selection
    """
    # TODO: Replace with actual batch prediction
    predictions = [0] * len(input_data.instances)
    probabilities = [0.95] * len(input_data.instances)

    return BatchPredictionOutput(
        predictions=predictions,
        probabilities=probabilities,
        count=len(predictions)
    )
```

---

## Part 3: Integrating ML Model

### 3.1 Train and Save a Model

Create `train_model.py`:

```python
"""
Train and save a model for the API.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import joblib
import os


def train_and_save_models():
    """Train models and save them."""
    # Load data
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Train Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_accuracy = rf_model.score(X_test, y_test)
    joblib.dump(rf_model, "models/random_forest.joblib")
    print(f"Random Forest accuracy: {rf_accuracy:.4f}")

    # Train Logistic Regression
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_accuracy = lr_model.score(X_test, y_test)
    joblib.dump(lr_model, "models/logistic_regression.joblib")
    print(f"Logistic Regression accuracy: {lr_accuracy:.4f}")

    # Save metadata
    metadata = {
        "feature_names": iris.feature_names,
        "target_names": iris.target_names.tolist(),
        "n_features": len(iris.feature_names),
        "n_classes": len(iris.target_names)
    }
    joblib.dump(metadata, "models/metadata.joblib")

    print("Models saved successfully!")


if __name__ == "__main__":
    train_and_save_models()
```

Run: `python train_model.py`

### 3.2 Complete ML API

Create `ml_api.py`:

```python
"""
Complete ML API with model integration.
"""
from fastapi import FastAPI, HTTPException, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from enum import Enum
import joblib
import numpy as np
from contextlib import asynccontextmanager
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================

class ModelType(str, Enum):
    RANDOM_FOREST = "random_forest"
    LOGISTIC_REGRESSION = "logistic_regression"


class PredictionInput(BaseModel):
    features: List[float] = Field(
        ...,
        description="Feature values for prediction",
        example=[5.1, 3.5, 1.4, 0.2]
    )
    model_type: Optional[ModelType] = ModelType.RANDOM_FOREST

    @validator('features')
    def validate_features(cls, v):
        if len(v) != 4:
            raise ValueError("Must provide exactly 4 features")
        return v


class PredictionOutput(BaseModel):
    prediction: int
    prediction_label: str
    probability: float
    probabilities: Dict[str, float]
    model_type: str


class BatchPredictionInput(BaseModel):
    instances: List[List[float]] = Field(..., min_items=1, max_items=1000)
    model_type: Optional[ModelType] = ModelType.RANDOM_FOREST


class BatchPredictionOutput(BaseModel):
    predictions: List[int]
    prediction_labels: List[str]
    probabilities: List[List[float]]
    count: int
    model_type: str


class ModelInfo(BaseModel):
    name: str
    version: str
    feature_names: List[str]
    target_names: List[str]
    n_features: int
    n_classes: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    version: str


# ============================================================================
# Model Manager
# ============================================================================

class ModelManager:
    """Manages ML model loading and inference."""

    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.metadata: Dict[str, Any] = {}
        self._loaded = False

    def load_models(self, model_dir: str = "models"):
        """Load all models from directory."""
        try:
            # Load models
            self.models["random_forest"] = joblib.load(
                f"{model_dir}/random_forest.joblib"
            )
            self.models["logistic_regression"] = joblib.load(
                f"{model_dir}/logistic_regression.joblib"
            )

            # Load metadata
            self.metadata = joblib.load(f"{model_dir}/metadata.joblib")
            self._loaded = True
            logger.info(f"Loaded {len(self.models)} models successfully")

        except FileNotFoundError as e:
            logger.error(f"Model file not found: {e}")
            raise RuntimeError("Models not found. Run train_model.py first.")

    def predict(
        self,
        features: List[float],
        model_type: str
    ) -> Dict[str, Any]:
        """Make prediction with specified model."""
        if not self._loaded:
            raise RuntimeError("Models not loaded")

        model = self.models.get(model_type)
        if model is None:
            raise ValueError(f"Unknown model type: {model_type}")

        X = np.array(features).reshape(1, -1)
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]

        return {
            "prediction": int(prediction),
            "prediction_label": self.metadata["target_names"][prediction],
            "probability": float(max(probabilities)),
            "probabilities": {
                name: float(prob)
                for name, prob in zip(
                    self.metadata["target_names"],
                    probabilities
                )
            }
        }

    def predict_batch(
        self,
        instances: List[List[float]],
        model_type: str
    ) -> Dict[str, Any]:
        """Make batch predictions."""
        if not self._loaded:
            raise RuntimeError("Models not loaded")

        model = self.models.get(model_type)
        if model is None:
            raise ValueError(f"Unknown model type: {model_type}")

        X = np.array(instances)
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        return {
            "predictions": predictions.tolist(),
            "prediction_labels": [
                self.metadata["target_names"][p] for p in predictions
            ],
            "probabilities": probabilities.tolist()
        }

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def loaded_models(self) -> List[str]:
        return list(self.models.keys())


# ============================================================================
# Application Setup
# ============================================================================

# Global model manager
model_manager = ModelManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting application...")
    try:
        model_manager.load_models()
    except RuntimeError as e:
        logger.warning(f"Could not load models: {e}")

    yield

    # Shutdown
    logger.info("Shutting down application...")


# Create FastAPI app
app = FastAPI(
    title="Iris Classification API",
    description="""
    A production-ready API for Iris flower classification.

    ## Features
    - Single and batch predictions
    - Multiple model support (Random Forest, Logistic Regression)
    - Automatic input validation
    - Detailed probability outputs

    ## Usage
    1. Use `/predict` for single predictions
    2. Use `/predict/batch` for batch predictions
    3. Use `/models/info` to get model metadata
    """,
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Dependency
# ============================================================================

def get_model_manager() -> ModelManager:
    """Dependency to get model manager."""
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Please try again later."
        )
    return model_manager


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/", tags=["General"])
def root():
    """Root endpoint."""
    return {
        "message": "Iris Classification API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model_manager.is_loaded else "degraded",
        models_loaded=model_manager.loaded_models,
        version="1.0.0"
    )


@app.get("/models/info", response_model=ModelInfo, tags=["Models"])
def get_model_info(manager: ModelManager = Depends(get_model_manager)):
    """Get model metadata and configuration."""
    return ModelInfo(
        name="Iris Classifier",
        version="1.0.0",
        feature_names=manager.metadata["feature_names"],
        target_names=manager.metadata["target_names"],
        n_features=manager.metadata["n_features"],
        n_classes=manager.metadata["n_classes"]
    )


@app.post("/predict", response_model=PredictionOutput, tags=["Predictions"])
def predict(
    input_data: PredictionInput,
    manager: ModelManager = Depends(get_model_manager)
):
    """
    Make a single prediction.

    **Input Features (Iris dataset):**
    1. sepal length (cm)
    2. sepal width (cm)
    3. petal length (cm)
    4. petal width (cm)

    **Output Classes:**
    - 0: setosa
    - 1: versicolor
    - 2: virginica
    """
    try:
        result = manager.predict(
            input_data.features,
            input_data.model_type.value
        )
        return PredictionOutput(
            **result,
            model_type=input_data.model_type.value
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionOutput,
    tags=["Predictions"]
)
def predict_batch(
    input_data: BatchPredictionInput,
    manager: ModelManager = Depends(get_model_manager)
):
    """Make batch predictions for multiple instances."""
    try:
        # Validate all instances have correct feature count
        for i, instance in enumerate(input_data.instances):
            if len(instance) != 4:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Instance {i} has {len(instance)} features, expected 4"
                )

        result = manager.predict_batch(
            input_data.instances,
            input_data.model_type.value
        )

        return BatchPredictionOutput(
            predictions=result["predictions"],
            prediction_labels=result["prediction_labels"],
            probabilities=result["probabilities"],
            count=len(result["predictions"]),
            model_type=input_data.model_type.value
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle ValueError exceptions."""
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=str(exc)
    )


# ============================================================================
# Run Application
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 3.3 Test the API

```bash
# Run the API
python train_model.py  # First, train the models
uvicorn ml_api:app --reload --port 8000
```

Test with curl:
```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2], "model_type": "random_forest"}'

# Batch prediction
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"instances": [[5.1, 3.5, 1.4, 0.2], [6.2, 2.9, 4.3, 1.3]], "model_type": "random_forest"}'
```

---

## Part 4: Testing the API

### 4.1 Create Test File

Create `test_api.py`:

```python
"""
Tests for the ML API.
"""
import pytest
from fastapi.testclient import TestClient
from ml_api import app, model_manager


@pytest.fixture(scope="module")
def client():
    """Create test client."""
    # Ensure models are loaded for testing
    try:
        model_manager.load_models()
    except RuntimeError:
        pytest.skip("Models not available")

    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]


class TestPredictEndpoint:
    """Tests for predict endpoint."""

    def test_valid_prediction(self, client):
        response = client.post(
            "/predict",
            json={"features": [5.1, 3.5, 1.4, 0.2]}
        )
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "probability" in data
        assert 0 <= data["probability"] <= 1

    def test_invalid_feature_count(self, client):
        response = client.post(
            "/predict",
            json={"features": [5.1, 3.5]}  # Only 2 features
        )
        assert response.status_code == 422  # Validation error

    def test_different_model_types(self, client):
        for model_type in ["random_forest", "logistic_regression"]:
            response = client.post(
                "/predict",
                json={
                    "features": [5.1, 3.5, 1.4, 0.2],
                    "model_type": model_type
                }
            )
            assert response.status_code == 200


class TestBatchPredictEndpoint:
    """Tests for batch predict endpoint."""

    def test_valid_batch_prediction(self, client):
        response = client.post(
            "/predict/batch",
            json={
                "instances": [
                    [5.1, 3.5, 1.4, 0.2],
                    [6.2, 2.9, 4.3, 1.3]
                ]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

Run tests:
```bash
pytest test_api.py -v
```

---

## Part 5: Advanced Features

### 5.1 Background Tasks

```python
"""
Using background tasks for async operations.
"""
from fastapi import BackgroundTasks
import time


def log_prediction(prediction: dict, duration: float):
    """Log prediction to file (background task)."""
    with open("predictions.log", "a") as f:
        f.write(f"{time.time()},{prediction},{duration}\n")


@app.post("/predict/logged")
def predict_with_logging(
    input_data: PredictionInput,
    background_tasks: BackgroundTasks,
    manager: ModelManager = Depends(get_model_manager)
):
    """Prediction with background logging."""
    start = time.time()

    result = manager.predict(
        input_data.features,
        input_data.model_type.value
    )

    duration = time.time() - start

    # Add background task
    background_tasks.add_task(
        log_prediction,
        result,
        duration
    )

    return PredictionOutput(**result, model_type=input_data.model_type.value)
```

### 5.2 File Upload for Batch Prediction

```python
"""
File upload for batch predictions.
"""
from fastapi import UploadFile, File
import pandas as pd
import io


@app.post("/predict/file", tags=["Predictions"])
async def predict_from_file(
    file: UploadFile = File(...),
    manager: ModelManager = Depends(get_model_manager)
):
    """
    Upload CSV file for batch predictions.

    CSV should have 4 columns (features) with no header.
    """
    # Read file content
    content = await file.read()

    # Parse CSV
    try:
        df = pd.read_csv(io.BytesIO(content), header=None)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse CSV: {str(e)}"
        )

    if df.shape[1] != 4:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 4 columns, got {df.shape[1]}"
        )

    # Make predictions
    result = manager.predict_batch(
        df.values.tolist(),
        "random_forest"
    )

    return {
        "filename": file.filename,
        "rows_processed": len(result["predictions"]),
        "predictions": result["predictions"],
        "prediction_labels": result["prediction_labels"]
    }
```

---

## Exercise: Build Your Own ML API

Build a complete API for a model of your choice:

1. **Choose a dataset** (e.g., from sklearn or Kaggle)
2. **Train and save a model**
3. **Create API with:**
   - Input validation with Pydantic
   - Single and batch prediction endpoints
   - Model info endpoint
   - Health check
   - Error handling
4. **Write tests** for all endpoints
5. **Document** using FastAPI's built-in docs

---

## Verification Checklist

- [ ] API starts without errors
- [ ] `/docs` shows Swagger documentation
- [ ] `/health` returns status
- [ ] `/predict` accepts valid input and returns predictions
- [ ] `/predict` rejects invalid input with proper error
- [ ] `/predict/batch` handles multiple instances
- [ ] All tests pass

---

## Submission

Submit:
1. `ml_api.py` - Your complete API implementation
2. `train_model.py` - Model training script
3. `test_api.py` - API tests
4. `requirements.txt` - Dependencies
5. Screenshot of Swagger UI with successful prediction

---

## Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [FastAPI Best Practices](https://github.com/zhanymkanov/fastapi-best-practices)
- [Testing FastAPI](https://fastapi.tiangolo.com/tutorial/testing/)
