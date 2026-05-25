# Lab 3: CI/CD Tutorial - GitHub Actions for ML Projects

## Overview
In this lab, you will learn how to set up Continuous Integration and Continuous Deployment (CI/CD) pipelines using GitHub Actions. You will create workflows for testing, building Docker images, and deploying ML applications.

**Duration:** 90 minutes
**Prerequisites:** Git/GitHub account, Docker basics, Python testing knowledge

---

## Part 1: GitHub Actions Fundamentals

### 1.1 What is GitHub Actions?

GitHub Actions is a CI/CD platform that allows you to automate:
- Running tests on every push/PR
- Building and publishing Docker images
- Deploying applications
- Running scheduled tasks
- And much more!

### 1.2 Key Concepts

| Concept | Description |
|---------|-------------|
| **Workflow** | Automated process defined in YAML |
| **Event** | Trigger that starts a workflow (push, PR, schedule) |
| **Job** | Set of steps that run on the same runner |
| **Step** | Individual task (run command, use action) |
| **Action** | Reusable unit of code |
| **Runner** | Server that runs workflows |

### 1.3 Workflow File Location

All workflow files go in `.github/workflows/` directory:
```
your-repo/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── cd.yml
│       └── scheduled.yml
├── src/
├── tests/
└── ...
```

---

## Part 2: Your First Workflow

### 2.1 Basic CI Workflow

Create `.github/workflows/ci.yml`:

```yaml
# Workflow name (displayed in GitHub UI)
name: CI Pipeline

# Triggers - when does this workflow run?
on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

# Jobs to run
jobs:
  test:
    # Runner to use
    runs-on: ubuntu-latest

    # Job steps
    steps:
      # Checkout code
      - name: Checkout code
        uses: actions/checkout@v4

      # Set up Python
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.10'

      # Install dependencies
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install pytest pytest-cov

      # Run tests
      - name: Run tests
        run: |
          pytest tests/ -v --cov=src --cov-report=xml

      # Upload coverage report
      - name: Upload coverage
        uses: codecov/codecov-action@v3
        with:
          files: ./coverage.xml
          fail_ci_if_error: false
```

### 2.2 Understanding Workflow Syntax

```yaml
# Name of the workflow
name: My Workflow

# Events that trigger the workflow
on:
  push:                          # On push to specific branches
    branches: [main]
    paths:                       # Only when these files change
      - 'src/**'
      - 'tests/**'
  pull_request:                  # On PR to specific branches
    branches: [main]
  schedule:                      # Scheduled runs (cron syntax)
    - cron: '0 0 * * *'         # Daily at midnight
  workflow_dispatch:             # Manual trigger
    inputs:
      environment:
        description: 'Deployment environment'
        required: true
        default: 'staging'

# Environment variables (available to all jobs)
env:
  PYTHON_VERSION: '3.10'

# Jobs definition
jobs:
  job-name:
    runs-on: ubuntu-latest       # Runner type

    # Job-specific environment variables
    env:
      DATABASE_URL: ${{ secrets.DATABASE_URL }}

    # Job outputs (can be used by other jobs)
    outputs:
      version: ${{ steps.version.outputs.value }}

    steps:
      - name: Step name
        id: step-id                # ID for referencing outputs
        uses: actions/action@v1    # Use a pre-built action
        with:                      # Action inputs
          input1: value1

      - name: Run command
        run: echo "Hello World"    # Run shell command

      - name: Multi-line command
        run: |
          echo "Line 1"
          echo "Line 2"

      - name: Conditional step
        if: github.event_name == 'push'
        run: echo "This was a push"
```

---

## Part 3: Complete ML CI/CD Pipeline

### 3.1 Project Structure

```
ml-project/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── cd.yml
│       └── model-training.yml
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── api.py
├── tests/
│   ├── __init__.py
│   ├── test_model.py
│   └── test_api.py
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

### 3.2 Comprehensive CI Workflow

Create `.github/workflows/ci.yml`:

```yaml
name: CI Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

env:
  PYTHON_VERSION: '3.10'

jobs:
  # Job 1: Linting and Code Quality
  lint:
    name: Lint & Format Check
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}

      - name: Install linting tools
        run: |
          pip install black flake8 isort mypy

      - name: Check formatting with Black
        run: black --check src/ tests/

      - name: Check imports with isort
        run: isort --check-only src/ tests/

      - name: Lint with flake8
        run: flake8 src/ tests/ --max-line-length=100

      - name: Type check with mypy
        run: mypy src/ --ignore-missing-imports
        continue-on-error: true  # Don't fail build on type errors

  # Job 2: Run Tests
  test:
    name: Run Tests
    runs-on: ubuntu-latest
    needs: lint  # Run after lint job

    strategy:
      matrix:
        python-version: ['3.9', '3.10', '3.11']

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python ${{ matrix.python-version }}
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Cache pip dependencies
        uses: actions/cache@v3
        with:
          path: ~/.cache/pip
          key: ${{ runner.os }}-pip-${{ hashFiles('requirements*.txt') }}
          restore-keys: |
            ${{ runner.os }}-pip-

      - name: Install dependencies
        run: |
          pip install --upgrade pip
          pip install -r requirements.txt
          pip install -r requirements-dev.txt

      - name: Run unit tests
        run: |
          pytest tests/ -v \
            --cov=src \
            --cov-report=xml \
            --cov-report=html \
            --junitxml=test-results.xml

      - name: Upload test results
        uses: actions/upload-artifact@v3
        if: always()
        with:
          name: test-results-${{ matrix.python-version }}
          path: |
            test-results.xml
            htmlcov/

      - name: Upload coverage to Codecov
        uses: codecov/codecov-action@v3
        if: matrix.python-version == '3.10'
        with:
          files: ./coverage.xml
          fail_ci_if_error: false

  # Job 3: Build Docker Image
  build:
    name: Build Docker Image
    runs-on: ubuntu-latest
    needs: test

    steps:
      - uses: actions/checkout@v4

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Build Docker image
        uses: docker/build-push-action@v5
        with:
          context: .
          push: false
          tags: ml-app:${{ github.sha }}
          cache-from: type=gha
          cache-to: type=gha,mode=max

      - name: Test Docker image
        run: |
          docker build -t ml-app:test .
          docker run --rm ml-app:test python -c "import src; print('Import successful')"

  # Job 4: Security Scan
  security:
    name: Security Scan
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - name: Run Trivy vulnerability scanner
        uses: aquasecurity/trivy-action@master
        with:
          scan-type: 'fs'
          scan-ref: '.'
          severity: 'CRITICAL,HIGH'
          exit-code: '0'  # Don't fail on vulnerabilities (change to '1' in production)
```

### 3.3 CD Workflow for Deployment

Create `.github/workflows/cd.yml`:

```yaml
name: CD Pipeline

on:
  push:
    branches: [main]
    tags: ['v*']
  workflow_dispatch:
    inputs:
      environment:
        description: 'Deployment environment'
        required: true
        default: 'staging'
        type: choice
        options:
          - staging
          - production

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: ${{ github.repository }}

jobs:
  # Build and push Docker image
  build-and-push:
    name: Build and Push Image
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write

    outputs:
      image-tag: ${{ steps.meta.outputs.tags }}

    steps:
      - uses: actions/checkout@v4

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Log in to Container Registry
        uses: docker/login-action@v3
        with:
          registry: ${{ env.REGISTRY }}
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - name: Extract metadata
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}
          tags: |
            type=ref,event=branch
            type=ref,event=pr
            type=semver,pattern={{version}}
            type=sha

      - name: Build and push
        uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          cache-from: type=gha
          cache-to: type=gha,mode=max

  # Deploy to staging
  deploy-staging:
    name: Deploy to Staging
    runs-on: ubuntu-latest
    needs: build-and-push
    if: github.ref == 'refs/heads/main'
    environment:
      name: staging
      url: https://staging.example.com

    steps:
      - name: Deploy to staging
        run: |
          echo "Deploying to staging..."
          echo "Image: ${{ needs.build-and-push.outputs.image-tag }}"
          # Add your deployment commands here
          # Example: kubectl set image deployment/ml-app ml-app=$IMAGE

  # Deploy to production (manual approval required)
  deploy-production:
    name: Deploy to Production
    runs-on: ubuntu-latest
    needs: [build-and-push, deploy-staging]
    if: startsWith(github.ref, 'refs/tags/v')
    environment:
      name: production
      url: https://api.example.com

    steps:
      - name: Deploy to production
        run: |
          echo "Deploying to production..."
          echo "Image: ${{ needs.build-and-push.outputs.image-tag }}"
          # Add your production deployment commands here
```

### 3.4 Model Training Workflow

Create `.github/workflows/model-training.yml`:

```yaml
name: Model Training

on:
  schedule:
    - cron: '0 2 * * 0'  # Weekly on Sunday at 2 AM
  workflow_dispatch:
    inputs:
      dataset_version:
        description: 'Dataset version to use'
        required: false
        default: 'latest'

jobs:
  train:
    name: Train Model
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.10'

      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install mlflow

      - name: Download training data
        env:
          DATA_URL: ${{ secrets.DATA_URL }}
        run: |
          # Download data from secure location
          echo "Downloading dataset version: ${{ inputs.dataset_version || 'latest' }}"
          # wget -O data/train.csv "$DATA_URL"

      - name: Train model
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: |
          python scripts/train.py \
            --dataset-version "${{ inputs.dataset_version || 'latest' }}" \
            --experiment-name "scheduled-training"

      - name: Evaluate model
        run: python scripts/evaluate.py

      - name: Upload model artifacts
        uses: actions/upload-artifact@v3
        with:
          name: trained-model
          path: models/
          retention-days: 30

      - name: Notify on completion
        if: always()
        uses: slackapi/slack-github-action@v1
        with:
          payload: |
            {
              "text": "Model training ${{ job.status }}: ${{ github.run_id }}"
            }
        env:
          SLACK_WEBHOOK_URL: ${{ secrets.SLACK_WEBHOOK_URL }}
```

---

## Part 4: Using Secrets and Variables

### 4.1 Setting Up Secrets

1. Go to repository Settings > Secrets and variables > Actions
2. Click "New repository secret"
3. Add secrets like:
   - `DOCKER_USERNAME`
   - `DOCKER_PASSWORD`
   - `AWS_ACCESS_KEY_ID`
   - `AWS_SECRET_ACCESS_KEY`
   - `MLFLOW_TRACKING_URI`

### 4.2 Using Secrets in Workflows

```yaml
jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: us-east-1

      - name: Login to Docker Hub
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKER_USERNAME }}
          password: ${{ secrets.DOCKER_PASSWORD }}

      - name: Deploy with environment variable
        env:
          API_KEY: ${{ secrets.API_KEY }}
        run: |
          ./deploy.sh
```

### 4.3 Environment Variables and Contexts

```yaml
jobs:
  example:
    runs-on: ubuntu-latest
    env:
      GLOBAL_VAR: "available to all steps"

    steps:
      - name: Use contexts
        env:
          STEP_VAR: "only in this step"
        run: |
          # GitHub context
          echo "Repository: ${{ github.repository }}"
          echo "Branch: ${{ github.ref_name }}"
          echo "SHA: ${{ github.sha }}"
          echo "Actor: ${{ github.actor }}"

          # Environment variables
          echo "Global: $GLOBAL_VAR"
          echo "Step: $STEP_VAR"

          # Runner context
          echo "OS: ${{ runner.os }}"
          echo "Temp dir: ${{ runner.temp }}"
```

---

## Part 5: Advanced Features

### 5.1 Matrix Strategy

```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false  # Continue other matrix jobs if one fails
      matrix:
        python-version: ['3.9', '3.10', '3.11']
        os: [ubuntu-latest, macos-latest]
        exclude:
          - os: macos-latest
            python-version: '3.9'
        include:
          - os: ubuntu-latest
            python-version: '3.10'
            coverage: true

    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Run coverage (only for specified matrix)
        if: matrix.coverage
        run: pytest --cov
```

### 5.2 Reusable Workflows

Create `.github/workflows/reusable-test.yml`:
```yaml
name: Reusable Test Workflow

on:
  workflow_call:
    inputs:
      python-version:
        required: true
        type: string
    secrets:
      codecov-token:
        required: false

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ inputs.python-version }}
      - run: pip install -r requirements.txt
      - run: pytest tests/
```

Use it in another workflow:
```yaml
name: CI

on: push

jobs:
  call-tests:
    uses: ./.github/workflows/reusable-test.yml
    with:
      python-version: '3.10'
    secrets:
      codecov-token: ${{ secrets.CODECOV_TOKEN }}
```

### 5.3 Composite Actions

Create `.github/actions/setup-ml-env/action.yml`:
```yaml
name: 'Setup ML Environment'
description: 'Set up Python and install ML dependencies'

inputs:
  python-version:
    description: 'Python version'
    required: false
    default: '3.10'

runs:
  using: 'composite'
  steps:
    - name: Set up Python
      uses: actions/setup-python@v5
      with:
        python-version: ${{ inputs.python-version }}

    - name: Install dependencies
      shell: bash
      run: |
        pip install --upgrade pip
        pip install -r requirements.txt
```

Use it:
```yaml
steps:
  - uses: actions/checkout@v4
  - uses: ./.github/actions/setup-ml-env
    with:
      python-version: '3.10'
```

---

## Part 6: Practical Exercise

### Exercise: Set Up CI/CD for Your Project

Create a complete CI/CD pipeline for the ML API from previous labs:

1. **CI Workflow** (`.github/workflows/ci.yml`):
   - Trigger on push and PR to main
   - Run linting (black, flake8)
   - Run tests with pytest
   - Build Docker image
   - Cache dependencies

2. **CD Workflow** (`.github/workflows/cd.yml`):
   - Trigger on push to main and version tags
   - Build and push Docker image to GitHub Container Registry
   - Deploy to staging (simulated)

### Starter Template

```yaml
name: CI/CD Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  # TODO: Add lint job

  # TODO: Add test job

  # TODO: Add build job

  # TODO: Add deploy job (only on main)
```

---

## Verification Checklist

- [ ] Workflow file is valid YAML
- [ ] Workflow appears in GitHub Actions tab
- [ ] CI runs on push and PR
- [ ] Tests pass in CI
- [ ] Docker image builds successfully
- [ ] Secrets are properly configured

---

## Submission

Submit:
1. `.github/workflows/ci.yml` - Your CI workflow
2. `.github/workflows/cd.yml` - Your CD workflow
3. Screenshot of successful workflow run
4. Screenshot of workflow visualization in GitHub

---

## Troubleshooting

### Common Issues

1. **Workflow not triggering**
   - Check file is in `.github/workflows/`
   - Check branch names match
   - Check YAML syntax

2. **Permission denied**
   - Add `permissions` block
   - Check secrets are set

3. **Cache not working**
   - Check cache key
   - Verify paths exist

4. **Docker build fails**
   - Check Dockerfile path
   - Verify context directory

---

## Additional Resources

- [GitHub Actions Documentation](https://docs.github.com/en/actions)
- [GitHub Actions Marketplace](https://github.com/marketplace?type=actions)
- [Workflow Syntax Reference](https://docs.github.com/en/actions/reference/workflow-syntax-for-github-actions)
- [GitHub Actions for ML](https://github.blog/2020-06-17-using-github-actions-for-mlops-data-science/)
