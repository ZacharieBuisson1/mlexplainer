"""Welcome page for MLExplainer Demo application."""

import streamlit as st

st.set_page_config(page_title="Welcome - MLExplainer Demo", page_icon="🏠")


def main():
    st.set_page_config(layout="wide")

    st.title("🏠 Welcome to MLExplainer")
    st.info(
        (
            "This demo is still work in progress. If you find any issue, open in github "
            "issue [here](https://github.com/ZacharieBuisson1/mlexplainer/issues) in the repo or send me an email : zacharie.buisson@orange.fr"
        ),
        icon="ℹ️",
    )
    st.markdown(
        """
    ## About MLExplainer
    
    MLExplainer is a Python library focused on machine learning explainability using 
    **SHAP (SHapley Additive exPlanations)** values for model interpretation.
    
    ### Key Features

    - **Binary Classification Explanations**: Detailed SHAP-based explanations for binary classification models
    - **Multiclass Classification Support**: Advanced explanations for multiclass classification tasks
    - **Regression Support**: SHAP explanations of regressors, in the unit of the target or in log space (Poisson, Tweedie, Gamma)
    - **Text Explanation Generation** ✨ NEW: Natural language explanations powered by SHAP + LLM/Templates
    - **Single Observation Predictions**: BinaryMLPredictor, MulticlassMLPredictor & RegressionMLPredictor for production inference
    - **Feature Type Handling**: Automatic processing of numerical, categorical, and string features
    - **Visualization Tools**: Rich plotting capabilities for feature-target relationships and SHAP values
    - **Validation Framework**: Built-in interpretation consistency validation
    
    ### Architecture Overview
    
    The library is built around core abstractions:
    
    - `BaseMLExplainer`: Abstract base class for all explainers
    - `compute_shap`: SHAP values of a model, in a fixed layout (`ShapResult`)
    - `BinaryMLExplainer`: Specialized explainer for binary classification
    - `MulticlassMLExplainer`: Specialized explainer for multiclass classification
    - `RegressionMLExplainer`: Specialized explainer for regression
    
    ### What You Can Do in This Demo

    This demonstration application showcases the key capabilities of MLExplainer:

    **📊 Classic Explainers (Global Model Analysis)**

    1. **Binary Classification Demo**:
       - Load sample data for binary classification
       - Train a model and generate SHAP explanations
       - Visualize global feature importance
       - Explore numerical and categorical feature relationships
       - Validate interpretation consistency

    2. **Multiclass Classification Demo**:
       - Work with multiclass classification datasets
       - Generate SHAP explanations for multiple classes
       - Visualize class-specific feature importance
       - Analyze feature behavior across different labels

    3. **Regression Demo**:
       - Predict a daily count of bike rentals (Poisson model) or medical charges in dollars
       - See which space the SHAP values are in: the unit of the target, or the log of a count
       - Compare the mean of the target with the SHAP values, feature by feature

    **💬 Text Explanations (Single Observation Inference)** ✨ NEW

    4. **Binary Text Explanation Demo**:
       - Make predictions on individual observations
       - Get SHAP contribution values for each feature
       - Generate natural language explanations (French/English)
       - Choose between Template mode (fast) or LLM mode (intelligent)
       - Understand which features drove a specific prediction

    5. **Multiclass Text Explanation Demo**:
       - Predict probabilities across multiple classes for one observation
       - Get per-label SHAP contributions and text explanations
       - Compare feature importance across different labels
       - Ideal for production inference with explanations

    6. **Regression Text Explanation Demo**:
       - Predict a value for one observation, in the unit of the target
       - Read the base value and the space of the contributions
       - Generate natural language explanations (French/English, template mode)
    
    ### Getting Started

    Use the sidebar navigation to explore:

    **Classic Explainers (Global Analysis):**
    - **Binary Classification**: Interactive demo with sample binary classification data
    - **Multiclass Classification**: Interactive demo with sample multiclass data
    - **Regression**: Interactive demo with two regression datasets

    **Text Explanations (Inference):** ✨ NEW
    - **Binary Text Explanation**: Make predictions with natural language explanations
    - **Multiclass Text Explanation**: Multi-class predictions with per-label explanations
    - **Regression Text Explanation**: Predicted values with natural language explanations

    Each demo page allows you to:
    - Load and explore sample datasets
    - Train models (XGBoost)
    - Generate SHAP-based explanations
    - (Text demos) Get natural language explanations for individual predictions
    - Visualize results interactively
    """
    )

    st.info(
        """
    💡 **Tips**:
    - **New users**: Start with Binary Classification to understand SHAP basics
    - **Production use cases**: Check out the Text Explanation demos for inference
    - **Advanced users**: Explore Multiclass Classification for complex scenarios
    """
    )

    st.markdown(
        """
    ### Technical Details
    
    - **SHAP Integration**: Leverages the SHAP library for generating explanations
    - **Flexible Model Support**: Works with any scikit-learn compatible model
    - **Data Processing**: Automatic feature type detection and preprocessing
    - **Visualization**: Rich matplotlib-based plotting with customizable options
    - **Validation**: Built-in correctness checks for interpretation quality
    """
    )


if __name__ == "__main__":
    main()
