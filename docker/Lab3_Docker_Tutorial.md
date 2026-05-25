# Lab 3: Docker Tutorial - Containerizing ML Applications

## Overview
In this lab, you will learn how to containerize machine learning applications using Docker. You will create Dockerfiles, build images, manage containers, and use Docker Compose for multi-service applications.

**Duration:** 90 minutes
**Prerequisites:** Docker installed (see Week 1 lab), basic command line skills

---

## Part 1: Docker Fundamentals Review

### 1.1 Verify Docker Installation

```bash
# Check Docker version
docker --version

# Check Docker Compose version
docker compose version

# Verify Docker is running
docker info
```

### 1.2 Essential Docker Commands

```bash
# Images
docker images                    # List images
docker pull python:3.10-slim     # Pull an image
docker rmi <image_id>            # Remove an image
docker image prune              # Remove unused images

# Containers
docker ps                       # List running containers
docker ps -a                    # List all containers
docker run <image>              # Run a container
docker stop <container_id>      # Stop a container
docker rm <container_id>        # Remove a container
docker container prune          # Remove stopped containers

# Logs and Inspection
docker logs <container_id>      # View container logs
docker inspect <container_id>   # Inspect container details
docker exec -it <container_id> bash  # Execute command in container
```

---

## Part 2: Dockerfile Basics

### 2.1 Anatomy of a Dockerfile

```dockerfile
# Base image - the starting point
FROM python:3.10-slim

# Metadata (optional but recommended)
LABEL maintainer="your.email@example.com"
LABEL version="1.0"
LABEL description="ML Model API"

# Set working directory inside container
WORKDIR /app

# Copy requirements first (for caching)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port (documentation only)
EXPOSE 8000

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 2.2 Dockerfile Instructions Reference

| Instruction | Purpose | Example |
|------------|---------|---------|
| `FROM` | Base image | `FROM python:3.10-slim` |
| `WORKDIR` | Set working directory | `WORKDIR /app` |
| `COPY` | Copy files from host | `COPY . .` |
| `ADD` | Copy files (with extras) | `ADD archive.tar.gz /app` |
| `RUN` | Execute command | `RUN pip install -r requirements.txt` |
| `ENV` | Set environment variable | `ENV DEBUG=false` |
| `EXPOSE` | Document port | `EXPOSE 8000` |
| `CMD` | Default command | `CMD ["python", "main.py"]` |
| `ENTRYPOINT` | Main executable | `ENTRYPOINT ["python"]` |
| `ARG` | Build-time variable | `ARG VERSION=1.0` |
| `VOLUME` | Create mount point | `VOLUME /data` |
| `USER` | Set user | `USER appuser` |
| `HEALTHCHECK` | Container health check | See example above |

---

## Part 3: Building an ML Application Container

### 3.1 Project Structure

Create the following structure:
```
ml-docker-app/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── model.py
│   └── config.py
├── models/
│   └── .gitkeep
├── tests/
│   └── test_api.py
├── Dockerfile
├── Dockerfile.dev
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
└── .dockerignore
```

### 3.2 Application Code

Create `app/config.py`:
```python
"""Application configuration."""
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings."""
    app_name: str = "ML Model API"
    debug: bool = False
    model_path: str = "/app/models"
    log_level: str = "INFO"

    class Config:
        env_file = ".env"


settings = Settings()
```

Create `app/model.py`:
```python
"""Model loading and inference."""
import joblib
import numpy as np
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import logging

logger = logging.getLogger(__name__)


class ModelService:
    """Service for model operations."""

    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        self.model = None
        self.metadata = None

    def load_model(self):
        """Load model from disk."""
        model_file = self.model_path / "model.joblib"
        if model_file.exists():
            self.model = joblib.load(model_file)
            self.metadata = joblib.load(self.model_path / "metadata.joblib")
            logger.info("Model loaded successfully")
        else:
            logger.warning("Model not found, training new model")
            self._train_and_save()

    def _train_and_save(self):
        """Train and save a new model."""
        iris = load_iris()

        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(iris.data, iris.target)

        self.metadata = {
            "feature_names": list(iris.feature_names),
            "target_names": list(iris.target_names)
        }

        self.model_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path / "model.joblib")
        joblib.dump(self.metadata, self.model_path / "metadata.joblib")
        logger.info("Model trained and saved")

    def predict(self, features: list) -> dict:
        """Make prediction."""
        X = np.array(features).reshape(1, -1)
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]

        return {
            "prediction": int(prediction),
            "label": self.metadata["target_names"][prediction],
            "probability": float(max(probabilities))
        }
```

Create `app/main.py`:
```python
"""FastAPI application."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from contextlib import asynccontextmanager
import logging

from app.config import settings
from app.model import ModelService

# Configure logging
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

# Initialize model service
model_service = ModelService(settings.model_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan."""
    logger.info("Starting application...")
    model_service.load_model()
    yield
    logger.info("Shutting down...")


# Create app
app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    lifespan=lifespan
)


# Schemas
class PredictRequest(BaseModel):
    features: List[float] = Field(..., min_items=4, max_items=4)


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probability: float


# Endpoints
@app.get("/")
def root():
    return {"app": settings.app_name, "status": "running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        result = model_service.predict(request.features)
        return PredictResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
```

Create `app/__init__.py`:
```python
"""ML Docker App."""
```

### 3.3 Requirements Files

Create `requirements.txt`:
```
fastapi==0.109.0
uvicorn[standard]==0.27.0
pydantic==2.5.3
pydantic-settings==2.1.0
scikit-learn==1.4.0
joblib==1.3.2
numpy==1.26.3
```

Create `requirements-dev.txt`:
```
-r requirements.txt
pytest==7.4.4
httpx==0.26.0
black==24.1.0
flake8==7.0.0
```

### 3.4 Dockerfiles

Create `Dockerfile`:
```dockerfile
# Production Dockerfile
FROM python:3.10-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Create non-root user for security
RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid 1000 --create-home appuser

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Create models directory
RUN mkdir -p /app/models && chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Create `Dockerfile.dev`:
```dockerfile
# Development Dockerfile
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies including dev
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Start with reload for development
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
```

### 3.5 Docker Ignore File

Create `.dockerignore`:
```
# Git
.git
.gitignore

# Python
__pycache__
*.py[cod]
*$py.class
*.so
.Python
.env
.venv
env/
venv/
.eggs/
*.egg-info/
*.egg

# IDE
.idea/
.vscode/
*.swp
*.swo

# Testing
.pytest_cache/
.coverage
htmlcov/

# Docker
Dockerfile*
docker-compose*
.docker/

# Documentation
docs/
*.md
!README.md

# Misc
.DS_Store
*.log
```

---

## Part 4: Building and Running

### 4.1 Build the Image

```bash
# Build production image
docker build -t ml-api:1.0 .

# Build with different Dockerfile
docker build -f Dockerfile.dev -t ml-api:dev .

# Build with build arguments
docker build --build-arg VERSION=1.0 -t ml-api:1.0 .

# View image details
docker images ml-api
docker history ml-api:1.0
```

### 4.2 Run the Container

```bash
# Run in foreground
docker run -p 8000:8000 ml-api:1.0

# Run in background (detached)
docker run -d -p 8000:8000 --name ml-api-container ml-api:1.0

# Run with environment variables
docker run -d -p 8000:8000 \
    -e DEBUG=true \
    -e LOG_LEVEL=DEBUG \
    --name ml-api-container ml-api:1.0

# Run with volume mount (persist models)
docker run -d -p 8000:8000 \
    -v $(pwd)/models:/app/models \
    --name ml-api-container ml-api:1.0

# View logs
docker logs -f ml-api-container

# Execute command in running container
docker exec -it ml-api-container bash
```

### 4.3 Test the Container

```bash
# Health check
curl http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

---

## Part 5: Docker Compose

### 5.1 Basic Docker Compose

Create `docker-compose.yml`:
```yaml
version: '3.8'

services:
  ml-api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - DEBUG=false
      - LOG_LEVEL=INFO
    volumes:
      - model-data:/app/models
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 10s
    restart: unless-stopped

volumes:
  model-data:
```

### 5.2 Development Docker Compose

Create `docker-compose.dev.yml`:
```yaml
version: '3.8'

services:
  ml-api-dev:
    build:
      context: .
      dockerfile: Dockerfile.dev
    ports:
      - "8000:8000"
    environment:
      - DEBUG=true
      - LOG_LEVEL=DEBUG
    volumes:
      - .:/app
      - /app/__pycache__
    command: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5.3 Multi-Service Docker Compose

Create `docker-compose.full.yml`:
```yaml
version: '3.8'

services:
  # ML API Service
  ml-api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - DEBUG=false
      - LOG_LEVEL=INFO
      - REDIS_URL=redis://redis:6379
    volumes:
      - model-data:/app/models
    depends_on:
      - redis
    networks:
      - ml-network
    restart: unless-stopped

  # Redis for caching
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data
    networks:
      - ml-network
    restart: unless-stopped

  # MLflow tracking server
  mlflow:
    image: python:3.10-slim
    ports:
      - "5000:5000"
    volumes:
      - mlflow-data:/mlflow
    command: >
      bash -c "pip install mlflow &&
               mlflow server
               --host 0.0.0.0
               --port 5000
               --backend-store-uri sqlite:///mlflow/mlflow.db
               --default-artifact-root /mlflow/artifacts"
    networks:
      - ml-network
    restart: unless-stopped

  # Nginx reverse proxy
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
    depends_on:
      - ml-api
    networks:
      - ml-network
    restart: unless-stopped

networks:
  ml-network:
    driver: bridge

volumes:
  model-data:
  redis-data:
  mlflow-data:
```

Create `nginx.conf`:
```nginx
events {
    worker_connections 1024;
}

http {
    upstream ml_api {
        server ml-api:8000;
    }

    server {
        listen 80;

        location / {
            proxy_pass http://ml_api;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        }

        location /health {
            proxy_pass http://ml_api/health;
        }
    }
}
```

### 5.4 Docker Compose Commands

```bash
# Start services
docker compose up

# Start in background
docker compose up -d

# Start specific service
docker compose up ml-api

# Use specific compose file
docker compose -f docker-compose.dev.yml up

# View logs
docker compose logs -f

# Stop services
docker compose down

# Stop and remove volumes
docker compose down -v

# Rebuild images
docker compose build

# Rebuild and start
docker compose up --build

# Scale services
docker compose up -d --scale ml-api=3

# View running services
docker compose ps
```

---

## Part 6: Multi-Stage Builds

### 6.1 Optimized Multi-Stage Dockerfile

```dockerfile
# Stage 1: Builder
FROM python:3.10-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Production
FROM python:3.10-slim as production

# Create non-root user
RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid 1000 --create-home appuser

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application
COPY --chown=appuser:appgroup app/ ./app/

# Create models directory
RUN mkdir -p /app/models && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 6.2 Compare Image Sizes

```bash
# Build both versions
docker build -t ml-api:single-stage .
docker build -f Dockerfile.multistage -t ml-api:multi-stage .

# Compare sizes
docker images | grep ml-api
```

---

## Part 7: Best Practices

### 7.1 Security Best Practices

```dockerfile
# 1. Use specific version tags
FROM python:3.10.13-slim  # Not python:latest

# 2. Run as non-root user
RUN useradd --create-home appuser
USER appuser

# 3. Don't store secrets in images
# Use environment variables or secrets management

# 4. Scan for vulnerabilities
# docker scan ml-api:1.0

# 5. Use read-only filesystem where possible
# docker run --read-only ml-api:1.0
```

### 7.2 Performance Best Practices

```dockerfile
# 1. Order instructions from least to most frequently changing
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .  # Code changes more often than requirements

# 2. Combine RUN commands
RUN apt-get update && \
    apt-get install -y --no-install-recommends package && \
    rm -rf /var/lib/apt/lists/*

# 3. Use .dockerignore to exclude unnecessary files

# 4. Use multi-stage builds to reduce image size

# 5. Use slim or alpine base images
```

---

## Exercise: Containerize Your Project

1. Take the ML API you built in the FastAPI lab
2. Create a production Dockerfile with:
   - Multi-stage build
   - Non-root user
   - Health check
   - Proper layer caching
3. Create a docker-compose.yml with:
   - ML API service
   - Volume for model persistence
   - Environment variables
4. Test locally and document the setup

---

## Verification Checklist

- [ ] Can build Docker image without errors
- [ ] Container starts and health check passes
- [ ] API responds to requests
- [ ] Models persist across container restarts (volume)
- [ ] docker-compose up starts all services
- [ ] Non-root user is used in container

---

## Submission

Submit:
1. `Dockerfile` - Production Dockerfile
2. `docker-compose.yml` - Compose configuration
3. `.dockerignore` - Ignore file
4. Screenshot of running container and successful API call
5. Output of `docker images` showing your image

---

## Additional Resources

- [Docker Documentation](https://docs.docker.com/)
- [Dockerfile Best Practices](https://docs.docker.com/develop/develop-images/dockerfile_best-practices/)
- [Docker Compose Documentation](https://docs.docker.com/compose/)
- [Python Docker Images](https://hub.docker.com/_/python)
