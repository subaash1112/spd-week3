"""
Lab 3: Streamlit Demo Application
=================================

This is a template for building ML demo applications with Streamlit.
Students can use this as a starting point for their project demos.

To run:
    pip install streamlit pandas numpy scikit-learn plotly
    streamlit run Lab3_Streamlit_Demo.py

Features demonstrated:
- Page configuration and layout
- Sidebar navigation
- Data upload and display
- Interactive visualizations
- Model inference UI
- Session state management
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import time
from typing import Optional, Tuple

# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="ML Demo App",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/yourrepo',
        'Report a bug': 'https://github.com/yourusername/yourrepo/issues',
        'About': '# ML Demo Application\nBuilt for Software Production course.'
    }
)

# ============================================================================
# Custom CSS (Optional)
# ============================================================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .stAlert {
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Session State Initialization
# ============================================================================

def init_session_state():
    """Initialize session state variables."""
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'predictions' not in st.session_state:
        st.session_state.predictions = None
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False

init_session_state()

# ============================================================================
# Helper Functions
# ============================================================================

@st.cache_data
def load_sample_data(dataset_name: str) -> Tuple[pd.DataFrame, np.ndarray, list, list]:
    """Load sample dataset."""
    if dataset_name == "Iris":
        data = load_iris()
    elif dataset_name == "Wine":
        data = load_wine()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    df['target_name'] = [data.target_names[i] for i in data.target]

    return df, data.target, list(data.feature_names), list(data.target_names)


@st.cache_resource
def train_model(X: np.ndarray, y: np.ndarray, n_estimators: int, max_depth: int):
    """Train a Random Forest model."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )
    model.fit(X, y)
    return model


def create_confusion_matrix_plot(y_true, y_pred, labels):
    """Create confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues"
    )
    fig.update_layout(title="Confusion Matrix")
    return fig


def create_feature_importance_plot(model, feature_names):
    """Create feature importance bar chart."""
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)

    fig = px.bar(
        importance_df,
        x='importance',
        y='feature',
        orientation='h',
        title='Feature Importance'
    )
    return fig

# ============================================================================
# Sidebar
# ============================================================================

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Data Explorer", "Model Training", "Predictions", "About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Settings")

# Theme selector (visual only - Streamlit handles actual theme)
theme = st.sidebar.selectbox("Theme", ["Light", "Dark"])

# ============================================================================
# Pages
# ============================================================================

# ----------------------------------------------------------------------------
# Home Page
# ----------------------------------------------------------------------------
if page == "Home":
    st.markdown('<h1 class="main-header">ML Demo Application</h1>', unsafe_allow_html=True)

    st.markdown("""
    Welcome to the ML Demo Application! This app demonstrates:

    - **Data Exploration**: Upload and visualize your data
    - **Model Training**: Train machine learning models with custom parameters
    - **Predictions**: Make predictions on new data
    - **Visualization**: Interactive charts and metrics

    Use the sidebar to navigate between pages.
    """)

    # Quick stats
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Available Datasets", value="2", delta=None)

    with col2:
        model_status = "Trained" if st.session_state.model_trained else "Not Trained"
        st.metric(label="Model Status", value=model_status)

    with col3:
        st.metric(label="Predictions Made", value=len(st.session_state.predictions) if st.session_state.predictions is not None else 0)

# ----------------------------------------------------------------------------
# Data Explorer Page
# ----------------------------------------------------------------------------
elif page == "Data Explorer":
    st.header("Data Explorer")

    # Data source selection
    data_source = st.radio("Select data source", ["Sample Dataset", "Upload CSV"])

    if data_source == "Sample Dataset":
        dataset_name = st.selectbox("Choose dataset", ["Iris", "Wine"])

        if st.button("Load Dataset"):
            with st.spinner("Loading data..."):
                df, target, feature_names, target_names = load_sample_data(dataset_name)
                st.session_state.data = df
                st.session_state.feature_names = feature_names
                st.session_state.target_names = target_names
                st.success(f"Loaded {dataset_name} dataset with {len(df)} samples!")

    else:
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.session_state.data = df
            st.success(f"Loaded {len(df)} rows!")

    # Display data if loaded
    if st.session_state.data is not None:
        df = st.session_state.data

        st.subheader("Data Preview")

        # Data preview options
        col1, col2 = st.columns(2)
        with col1:
            n_rows = st.slider("Rows to display", 5, 100, 10)
        with col2:
            show_stats = st.checkbox("Show statistics", value=True)

        st.dataframe(df.head(n_rows), use_container_width=True)

        if show_stats:
            st.subheader("Data Statistics")
            st.dataframe(df.describe(), use_container_width=True)

        # Visualizations
        st.subheader("Data Visualization")

        viz_type = st.selectbox("Visualization type", ["Histogram", "Scatter Plot", "Box Plot", "Correlation Heatmap"])

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if viz_type == "Histogram":
            col = st.selectbox("Select column", numeric_cols)
            bins = st.slider("Number of bins", 10, 100, 30)
            fig = px.histogram(df, x=col, nbins=bins, title=f"Distribution of {col}")
            st.plotly_chart(fig, use_container_width=True)

        elif viz_type == "Scatter Plot":
            col1, col2 = st.columns(2)
            with col1:
                x_col = st.selectbox("X axis", numeric_cols)
            with col2:
                y_col = st.selectbox("Y axis", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)

            color_col = st.selectbox("Color by", [None] + df.columns.tolist())
            fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=f"{x_col} vs {y_col}")
            st.plotly_chart(fig, use_container_width=True)

        elif viz_type == "Box Plot":
            col = st.selectbox("Select column", numeric_cols)
            group_col = st.selectbox("Group by", [None] + df.columns.tolist())
            fig = px.box(df, y=col, x=group_col, title=f"Box Plot of {col}")
            st.plotly_chart(fig, use_container_width=True)

        elif viz_type == "Correlation Heatmap":
            corr = df[numeric_cols].corr()
            fig = px.imshow(corr, text_auto=True, title="Correlation Matrix")
            st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# Model Training Page
# ----------------------------------------------------------------------------
elif page == "Model Training":
    st.header("Model Training")

    if st.session_state.data is None:
        st.warning("Please load data first in the Data Explorer page.")
    else:
        df = st.session_state.data

        st.subheader("Model Configuration")

        col1, col2 = st.columns(2)

        with col1:
            # Feature selection
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'target' in numeric_cols:
                numeric_cols.remove('target')
            features = st.multiselect("Select features", numeric_cols, default=numeric_cols[:4] if len(numeric_cols) >= 4 else numeric_cols)

            # Target selection
            target_col = st.selectbox("Select target column", df.columns.tolist(), index=df.columns.tolist().index('target') if 'target' in df.columns else 0)

        with col2:
            # Hyperparameters
            n_estimators = st.slider("Number of estimators", 10, 500, 100, step=10)
            max_depth = st.slider("Max depth", 1, 20, 5)
            test_size = st.slider("Test size", 0.1, 0.5, 0.2, step=0.05)

        if st.button("Train Model", type="primary"):
            if len(features) < 1:
                st.error("Please select at least one feature.")
            else:
                with st.spinner("Training model..."):
                    # Prepare data
                    X = df[features].values
                    y = df[target_col].values

                    # Split data
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42
                    )

                    # Train model
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)

                    model = train_model(X_train, y_train, n_estimators, max_depth)

                    # Store in session state
                    st.session_state.model = model
                    st.session_state.model_trained = True
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    st.session_state.selected_features = features

                    # Evaluate
                    y_pred = model.predict(X_test)
                    accuracy = accuracy_score(y_test, y_pred)

                    st.success(f"Model trained successfully! Test accuracy: {accuracy:.4f}")

        # Display model metrics if trained
        if st.session_state.model_trained:
            st.subheader("Model Performance")

            model = st.session_state.model
            X_test = st.session_state.X_test
            y_test = st.session_state.y_test
            y_pred = model.predict(X_test)

            # Metrics
            col1, col2 = st.columns(2)

            with col1:
                # Confusion matrix
                if hasattr(st.session_state, 'target_names'):
                    labels = st.session_state.target_names
                else:
                    labels = [str(i) for i in np.unique(y_test)]
                fig = create_confusion_matrix_plot(y_test, y_pred, labels)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Feature importance
                fig = create_feature_importance_plot(model, st.session_state.selected_features)
                st.plotly_chart(fig, use_container_width=True)

            # Classification report
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df, use_container_width=True)

# ----------------------------------------------------------------------------
# Predictions Page
# ----------------------------------------------------------------------------
elif page == "Predictions":
    st.header("Make Predictions")

    if not st.session_state.model_trained:
        st.warning("Please train a model first in the Model Training page.")
    else:
        st.subheader("Enter Feature Values")

        features = st.session_state.selected_features
        input_values = []

        # Create input fields for each feature
        cols = st.columns(min(len(features), 4))
        for i, feature in enumerate(features):
            with cols[i % 4]:
                val = st.number_input(
                    feature,
                    value=0.0,
                    format="%.4f",
                    key=f"input_{feature}"
                )
                input_values.append(val)

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Predict", type="primary"):
                model = st.session_state.model
                X_input = np.array(input_values).reshape(1, -1)

                prediction = model.predict(X_input)[0]
                probabilities = model.predict_proba(X_input)[0]

                # Store prediction
                if st.session_state.predictions is None:
                    st.session_state.predictions = []
                st.session_state.predictions.append({
                    'input': input_values,
                    'prediction': prediction,
                    'probabilities': probabilities
                })

                # Display result
                st.success(f"Prediction: **{prediction}**")

                if hasattr(st.session_state, 'target_names'):
                    st.info(f"Class: **{st.session_state.target_names[prediction]}**")

                # Show probabilities
                st.subheader("Class Probabilities")
                if hasattr(st.session_state, 'target_names'):
                    prob_df = pd.DataFrame({
                        'Class': st.session_state.target_names,
                        'Probability': probabilities
                    })
                else:
                    prob_df = pd.DataFrame({
                        'Class': range(len(probabilities)),
                        'Probability': probabilities
                    })

                fig = px.bar(prob_df, x='Class', y='Probability', title='Prediction Probabilities')
                st.plotly_chart(fig, use_container_width=True)

        # Batch predictions
        st.subheader("Batch Predictions")
        uploaded_file = st.file_uploader("Upload CSV for batch predictions", type=['csv'])

        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write("Preview:", batch_df.head())

            if st.button("Run Batch Predictions"):
                # Check if required features exist
                missing_features = set(features) - set(batch_df.columns)
                if missing_features:
                    st.error(f"Missing features in uploaded file: {missing_features}")
                else:
                    X_batch = batch_df[features].values
                    predictions = st.session_state.model.predict(X_batch)
                    batch_df['prediction'] = predictions

                    st.write("Results:")
                    st.dataframe(batch_df, use_container_width=True)

                    # Download button
                    csv = batch_df.to_csv(index=False)
                    st.download_button(
                        label="Download Predictions",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )

# ----------------------------------------------------------------------------
# About Page
# ----------------------------------------------------------------------------
elif page == "About":
    st.header("About This Application")

    st.markdown("""
    ## ML Demo Application

    This application was built as part of the **Software Production for Data Science** course
    to demonstrate how to create interactive ML demos using Streamlit.

    ### Features

    - **Data Explorer**: Load and visualize datasets with interactive charts
    - **Model Training**: Train Random Forest models with customizable hyperparameters
    - **Predictions**: Make single or batch predictions with your trained model
    - **Visualizations**: Interactive plots using Plotly

    ### Technology Stack

    - **Streamlit**: Web application framework
    - **Scikit-learn**: Machine learning library
    - **Plotly**: Interactive visualization
    - **Pandas**: Data manipulation

    ### Usage

    1. Start with the **Data Explorer** to load a dataset
    2. Go to **Model Training** to train a classifier
    3. Use **Predictions** to make predictions on new data

    ### Source Code

    ```python
    # To run this application:
    pip install streamlit pandas numpy scikit-learn plotly
    streamlit run Lab3_Streamlit_Demo.py
    ```

    ### Author

    Created for educational purposes.
    """)

    st.markdown("---")

    # Display system info
    st.subheader("Session Information")

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Session State Keys:**")
        st.json(list(st.session_state.keys()))

    with col2:
        st.write("**Model Trained:**", st.session_state.model_trained)
        if st.session_state.data is not None:
            st.write("**Data Shape:**", st.session_state.data.shape)

# ============================================================================
# Footer
# ============================================================================

st.sidebar.markdown("---")
st.sidebar.markdown("**ML Demo App v1.0**")
st.sidebar.markdown("Built with Streamlit")
