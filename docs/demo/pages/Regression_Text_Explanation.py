"""Regression Text Explanation Demo page for MLExplainer application."""

import json
import math
import os

import streamlit as st
from pandas import CategoricalDtype, DataFrame, read_csv
from pandas.api.types import is_integer_dtype, is_string_dtype
from xgboost import XGBRegressor

from mlexplainer import RegressionMLPredictor

st.set_page_config(
    page_title="Regression Text Explanation - MLExplainer Demo", page_icon="💬"
)

DATASETS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "datasets", "regression_datasets"
)

# Target, XGBoost objective, unit and default target name of each dataset.
TARGETS = {"bike": "cnt", "insurance": "charges"}
OBJECTIVES = {"bike": "count:poisson", "insurance": "reg:squarederror"}
TARGET_NAMES = {"bike": "rentals", "insurance": "charges"}

# Readable names of the features, in the language of the explanation.
FEATURE_MAPPINGS = {
    "bike": {
        "fr": {
            "temp": "température (°C)",
            "atemp": "température ressentie (°C)",
            "hum": "humidité (%)",
            "windspeed": "vitesse du vent (km/h)",
            "yr": "année",
            "season": "saison",
            "weathersit": "météo",
        },
        "en": {
            "temp": "temperature (°C)",
            "atemp": "feeling temperature (°C)",
            "hum": "humidity (%)",
            "windspeed": "wind speed (km/h)",
            "yr": "year",
            "weathersit": "weather",
        },
    },
    "insurance": {
        "fr": {
            "smoker": "fumeur",
            "bmi": "indice de masse corporelle",
            "age": "âge",
            "children": "nombre d'enfants",
        },
        "en": {
            "smoker": "smoker",
            "bmi": "body mass index",
            "children": "number of children",
        },
    },
}


def format_target(dataset_name: str, value: float) -> str:
    """A value of the target, in its unit."""
    if dataset_name == "bike":
        return f"{value:,.0f} rentals"
    return f"${value:,.2f}"


def read_bike() -> DataFrame:
    """Read day.csv as published by UCI, with readable features.

    season and weathersit become text; temp, atemp, hum and windspeed get back
    their real units (the published file divides them by their maximum).
    """
    dataset = read_csv(os.path.join(DATASETS_DIR, "day.csv"), sep=",")
    # Coding read from the dates (dteday): 1 runs from Dec 21 to Mar 20, i.e.
    # winter, not "springer" as the UCI Readme says.
    dataset["season"] = dataset["season"].map(
        {1: "winter", 2: "spring", 3: "summer", 4: "fall"}
    )
    dataset["weathersit"] = dataset["weathersit"].map(
        {1: "clear", 2: "mist", 3: "light rain/snow", 4: "heavy rain/snow"}
    )
    dataset["yr"] = dataset["yr"].map({0: 2011, 1: 2012})
    dataset["temp"] = dataset["temp"] * 41  # °C
    dataset["atemp"] = dataset["atemp"] * 50  # °C, feeling temperature
    dataset["hum"] = dataset["hum"] * 100  # %
    dataset["windspeed"] = dataset["windspeed"] * 67  # km/h
    # instant and dteday identify the day; casual + registered = cnt (leak).
    return dataset.drop(columns=["instant", "dteday", "casual", "registered"])


def load_dataset(dataset_name: str) -> None:
    """Load selected dataset for regression."""
    if dataset_name == "bike":
        if "bike_text_dataset" not in st.session_state:
            st.session_state["bike_text_dataset"] = read_bike()
            st.session_state["bike_text_target"] = TARGETS["bike"]

        st.markdown(
            "You chose the Bike Sharing dataset (daily data, 731 days of 2011 and 2012, "
            "Capital Bikeshare, Washington D.C.). The goal is to predict `cnt`, the number "
            "of bikes rented in a day. Source: "
            "[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), "
            "Fanaee-T, H. and Gama, J. (2013), *Event labeling combining ensemble detectors "
            "and background knowledge*, Progress in Artificial Intelligence. "
            "License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
        )

    elif dataset_name == "insurance":
        if "insurance_text_dataset" not in st.session_state:
            st.session_state["insurance_text_dataset"] = read_csv(
                os.path.join(DATASETS_DIR, "insurance.csv"), sep=","
            )
            st.session_state["insurance_text_target"] = TARGETS["insurance"]

        st.markdown(
            "You chose the Medical Cost Personal dataset (1,338 insured people). The goal "
            "is to predict `charges`, the medical costs billed by the health insurance, "
            "in dollars. Source: Brett Lantz, *Machine Learning with R*, "
            "[raw file](https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv). "
            "License: not specified by the source."
        )


def main():
    st.title("💬 Regression - Text Explanation Demo")
    st.info(
        (
            "This demo showcases the text explanation feature of MLExplainer for a regressor. "
            "Make predictions on individual observations and get natural language explanations "
            "powered by SHAP values and template-based generation."
        ),
        icon="✨",
    )
    st.markdown(
        """
    This demo demonstrates the **RegressionMLPredictor** with the `predict_with_text_explanation()` method.

    **Key Features:**
    - 📊 Predict a value for a single observation, in the unit of the target
    - 🔍 Get SHAP contribution values for each feature
    - 💬 Generate natural language explanations in French or English
    """
    )

    # Dataset selection
    st.header("1. Dataset Selection")
    dataset_options = ["bike", "insurance"]
    selected_dataset = st.selectbox(
        "Choose a dataset for regression:",
        dataset_options,
        help="bike: a count, explained in log space. insurance: an amount in dollars.",
    )

    if selected_dataset:
        load_dataset(selected_dataset)

        df = st.session_state[f"{selected_dataset}_text_dataset"]
        target = st.session_state[f"{selected_dataset}_text_target"]
        feature_names = [col for col in df.columns.tolist() if col != target]

        st.code(
            (
                "# Load the given dataset\n"
                "from pandas import read_csv\n"
                f"{selected_dataset}_dataset = read_csv(PATH, sep=',')"
            ),
            language="python",
        )

        st.success(f"Loaded {selected_dataset}")
        st.write("First 5 rows:")
        st.dataframe(df.head(5))

        dataset = df[feature_names]
        dataset_target = df[target]

        # Model Training
        st.markdown("---")
        st.header("2. Model Training")

        st.write("Selected features for training:")
        st.write(feature_names)

        objective = OBJECTIVES[selected_dataset]
        st.code(
            (
                "# Train XGBoost model\n"
                "from xgboost import XGBRegressor\n"
                f"model = XGBRegressor(objective={objective!r}, n_estimators=100, random_state=42, enable_categorical=True)\n"
                "model.fit(x_train, y_train)"
            ),
            language="python",
        )

        if st.button("Train XGBoost Model", key="train_btn"):
            train = dataset.copy()
            with st.spinner("Training model..."):
                for feature in feature_names:
                    if is_string_dtype(train[feature]):
                        train[feature] = train[feature].astype("category")

                model = XGBRegressor(
                    objective=objective,
                    n_estimators=100,
                    random_state=42,
                    enable_categorical=True,
                )
                model.fit(train[feature_names], dataset_target)

                st.session_state["regression_text_train"] = train
                st.session_state["regression_text_model"] = model
                # The model belongs to this dataset: changing the dataset asks
                # for a new training.
                st.session_state["regression_text_model_dataset"] = selected_dataset
                st.success("✅ Model trained successfully!")

        # Prediction with Text Explanation
        if st.session_state.get("regression_text_model_dataset") == selected_dataset:
            train = st.session_state["regression_text_train"]
            st.markdown("---")
            st.header("3. Single Observation Prediction with Text Explanation")

            st.markdown(
                """
            Now let's predict a single observation and generate a natural language explanation.

            **How it works:**
            1. Initialize the RegressionMLPredictor with your trained model
            2. Provide a single observation (as dict or DataFrame row)
            3. Get structured JSON output + natural language explanation
            """
            )
            st.info(
                "A regression has the **template** mode only: the prompts of the LLM mode "
                "speak of a probability, so `mode=\"llm\"` raises a `ValueError` for "
                "`RegressionMLPredictor`.",
                icon="ℹ️",
            )

            st.code(
                (
                    "# Initialize predictor\n"
                    "from mlexplainer import RegressionMLPredictor\n"
                    "predictor = RegressionMLPredictor(model=model, x_train=x_train)\n"
                    "predictor.output_space  # space of the contributions: 'identity' or 'log'\n\n"
                    "# Make prediction with text explanation\n"
                    "observation = {'feature1': value1, 'feature2': value2, ...}\n"
                    "result = predictor.predict_with_text_explanation(\n"
                    "    observation=observation,\n"
                    "    mode='template',\n"
                    "    language='fr',    # or 'en'\n"
                    "    top_n=3,\n"
                    f"    target_name={TARGET_NAMES[selected_dataset]!r}\n"
                    ")"
                ),
                language="python",
            )

            # Create input form for observation
            st.subheader("📝 Configure Your Observation")

            col1, col2 = st.columns(2)
            with col1:
                language = st.radio(
                    "Language:",
                    ["fr", "en"],
                    help="Choose French or English explanations",
                )

            with col2:
                top_n = st.slider(
                    "Number of top features to explain:",
                    min_value=1,
                    max_value=min(5, len(feature_names)),
                    value=3,
                )
                target_name = st.text_input(
                    "Target name (for explanation):",
                    value=TARGET_NAMES[selected_dataset],
                )

            # Feature name mapping (optional)
            with st.expander("🔧 Advanced: Feature Name Mapping (Optional)"):
                st.markdown(
                    "Provide human-readable names for technical feature names. "
                    "This helps generate more natural explanations."
                )
                feature_mapping = {}

                st.write(f"Example mapping for {selected_dataset} dataset:")
                if st.checkbox(f"Use default {selected_dataset} mapping"):
                    feature_mapping = FEATURE_MAPPINGS[selected_dataset][language]
                    st.json(feature_mapping)

                if not feature_mapping:
                    mapping_json = st.text_area(
                        "Enter custom mapping as JSON (optional):",
                        value="{}",
                        help='Example: {"bmi": "body mass index", "temp": "temperature"}',
                    )
                    try:
                        feature_mapping = json.loads(mapping_json)
                    except json.JSONDecodeError:
                        st.error("Invalid JSON format")
                        feature_mapping = {}

            # Select or create observation
            st.subheader("🎯 Select an Observation")

            observation_source = st.radio(
                "Observation source:",
                ["Sample from dataset", "Custom observation"],
            )

            if observation_source == "Sample from dataset":
                row_index = st.number_input(
                    "Select row index from dataset:",
                    min_value=0,
                    max_value=len(train) - 1,
                    value=0,
                )
                observation = train[feature_names].iloc[row_index].to_dict()
                st.write("Selected observation:")
                st.json(observation)
                st.write(
                    f"Observed {target}: {format_target(selected_dataset, float(dataset_target.iloc[row_index]))}"
                )

            else:
                st.write("Create custom observation:")
                observation = {}
                cols = st.columns(2)
                for idx, feature in enumerate(feature_names):
                    with cols[idx % 2]:
                        column = train[feature]
                        if isinstance(column.dtype, CategoricalDtype):
                            observation[feature] = st.selectbox(
                                f"{feature}:",
                                options=column.cat.categories.tolist(),
                                key=f"regression_custom_{feature}",
                            )
                        elif is_integer_dtype(column):
                            observation[feature] = st.number_input(
                                f"{feature}:",
                                min_value=int(column.min()),
                                max_value=int(column.max()),
                                value=int(column.median()),
                                key=f"regression_custom_{feature}",
                            )
                        else:
                            observation[feature] = st.number_input(
                                f"{feature}:",
                                min_value=float(column.min()),
                                max_value=float(column.max()),
                                value=float(column.mean()),
                                key=f"regression_custom_{feature}",
                            )

            # Generate prediction and explanation
            if st.button("🚀 Generate Prediction & Explanation", type="primary"):
                predictor = RegressionMLPredictor(
                    model=st.session_state["regression_text_model"],
                    x_train=train[feature_names],
                )

                with st.spinner("Generating prediction and explanation..."):
                    try:
                        result = predictor.predict_with_text_explanation(
                            observation=observation,
                            mode="template",
                            language=language,
                            top_n=top_n,
                            target_name=target_name,
                            feature_name_mapping=feature_mapping,
                        )
                    except Exception as e:
                        st.error(f"Error during prediction: {e!s}")
                        return

                st.success("✅ Prediction complete!")

                # Main result
                st.markdown("---")
                st.subheader("📊 Prediction Result")

                output_space = result["output_space"]
                base_value = result["base_value"]
                total = base_value + sum(result["contributions"].values())

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        f"Predicted {target}",
                        format_target(selected_dataset, result["prediction"]),
                        help="model.predict(observation)",
                    )
                with col2:
                    st.metric(
                        "Base value",
                        f"{base_value:,.4f}" if output_space == "log" else f"{base_value:,.2f}",
                        help="Mean output of the model on the training data, in output_space",
                    )
                with col3:
                    st.metric("Output space", output_space)

                if output_space == "log":
                    st.markdown(
                        "The contributions are in **log of the predicted count** (Poisson model): "
                        f"base value + sum of the contributions = {total:.4f}, and "
                        f"exp({total:.4f}) = {math.exp(total):,.1f} rentals, the prediction. "
                        f"The base value is exp({base_value:.4f}) = "
                        f"{format_target(selected_dataset, math.exp(base_value))}; "
                        "a contribution of +0.2 multiplies the prediction by exp(0.2) ≈ 1.22."
                    )
                else:
                    st.markdown(
                        "The contributions are in **dollars**, the unit of the target: "
                        f"base value + sum of the contributions = {format_target(selected_dataset, total)}, "
                        "the prediction."
                    )

                # Text explanation (highlighted)
                st.markdown("---")
                st.subheader("💬 Natural Language Explanation")
                st.info(result["explanation_text"], icon="💡")

                # Detailed breakdown
                with st.expander("🔍 Detailed SHAP Contributions"):
                    st.markdown("**Top Contributing Features:**")
                    for idx, feature_info in enumerate(result["top_features"], 1):
                        impact_emoji = (
                            "📈" if feature_info["impact"] == "positive" else "📉"
                        )
                        st.markdown(
                            f"{idx}. {impact_emoji} **{feature_info['name']}** "
                            f"(value: `{feature_info['value']}`) → "
                            f"Contribution: `{feature_info['contribution']:+.4f}`"
                        )

                    st.markdown("**All SHAP Contributions:**")
                    st.dataframe(DataFrame([result["contributions"]]))

                # Full JSON output
                with st.expander("📄 Full JSON Output"):
                    st.json(result)


if __name__ == "__main__":
    main()
