"""Regression Demo page for MLExplainer application."""

import os

import streamlit as st
from matplotlib.figure import Figure
from pandas import DataFrame, read_csv
from pandas.api.types import is_string_dtype
from xgboost import XGBRegressor

from mlexplainer import RegressionMLExplainer

st.set_page_config(page_title="Regression - MLExplainer Demo", page_icon="📉")

DATASETS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "datasets", "regression_datasets"
)

# Target, XGBoost objective and example feature of each dataset.
TARGETS = {"bike": "cnt", "insurance": "charges"}
OBJECTIVES = {"bike": "count:poisson", "insurance": "reg:squarederror"}
EXAMPLE_FEATURES = {"bike": "temp", "insurance": "smoker"}


def show_figures(figures: dict[str, Figure]) -> None:
    """Render the figures of explain() in the page.

    explain() creates them outside pyplot: nothing to close.
    """
    for fig in figures.values():
        st.pyplot(fig)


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
        if "bike_dataset" not in st.session_state:
            st.session_state["bike_dataset"] = read_bike()
            st.session_state["bike_target"] = TARGETS["bike"]

        st.markdown(
            "You chose the Bike Sharing dataset (daily data, 731 days of 2011 and 2012, "
            "Capital Bikeshare, Washington D.C.). The goal is to predict `cnt`, the number "
            "of bikes rented in a day. Source: "
            "[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), "
            "Fanaee-T, H. and Gama, J. (2013), *Event labeling combining ensemble detectors "
            "and background knowledge*, Progress in Artificial Intelligence. "
            "License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
            "Features made readable at loading: `season` and `weathersit` as text, `yr` as "
            "the year, `temp` and `atemp` in °C, `hum` in %, `windspeed` in km/h. "
            "`casual` and `registered` are dropped: their sum is the target."
        )

    elif dataset_name == "insurance":
        if "insurance_dataset" not in st.session_state:
            st.session_state["insurance_dataset"] = read_csv(
                os.path.join(DATASETS_DIR, "insurance.csv"), sep=","
            )
            st.session_state["insurance_target"] = TARGETS["insurance"]

        st.markdown(
            "You chose the Medical Cost Personal dataset (1,338 insured people). The goal "
            "is to predict `charges`, the medical costs billed by the health insurance, "
            "in dollars. Source: Brett Lantz, *Machine Learning with R*, "
            "[raw file](https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv). "
            "License: not specified by the source."
        )


def main():
    st.title("Regression Demo")
    st.info(
        (
            "This demo is still work in progress. If you find any issue, open in github "
            "issue [here](https://github.com/ZacharieBuisson1/mlexplainer/issues) in the repo or send me an email : zacharie.buisson@orange.fr"
        ),
        icon="ℹ️",
    )
    st.markdown(
        """
    This demo showcases the MLExplainer library for regression tasks.
    Select a dataset, train a model, and explore SHAP-based explanations.
    """
    )

    # Dataset selection dropdown
    st.header("1. Dataset Selection")
    dataset_options = ["bike", "insurance"]
    selected_dataset = st.selectbox(
        "Choose a dataset for regression:",
        dataset_options,
        help="bike: a count, explained in log space. insurance: an amount in dollars.",
    )

    if selected_dataset:
        # Load the selected dataset in memory
        load_dataset(selected_dataset)

        # Retrieve dataset and target from session state
        df = st.session_state[f"{selected_dataset}_dataset"]
        target = st.session_state[f"{selected_dataset}_target"]
        feature_names = [col for col in df.columns.tolist() if col != target]

        st.code(
            (
                "# Load the given dataset \n"
                "from pandas import read_csv \n"
                f"{selected_dataset}_dataset = read_csv(PATH, sep=',')"
            ),
            language="python",
        )

        st.success(f"Loaded {selected_dataset}")
        st.write("First 2 rows:")
        st.dataframe(df.head(2))

        dataset = df[feature_names]
        dataset_target = df[target]

        st.markdown("---")
        st.header("2. Model Training")

        st.session_state["regression_selected_features"] = feature_names
        st.write("List of preselected features :")
        st.write(feature_names)

        objective = OBJECTIVES[selected_dataset]
        st.code(
            (
                f"# Model trained using XGBRegressor (objective={objective!r}) with 100 estimators and random_state=42. \n"
                f"model = XGBRegressor(objective={objective!r}, n_estimators=100, random_state=42, enable_categorical=True) \n"
                "model.fit(dataset, dataset_target)\n"
            ),
            language="python",
        )
        if selected_dataset == "bike":
            st.markdown(
                "`cnt` is a count: the model uses a Poisson objective, which predicts "
                "the logarithm of the expected count. Its SHAP values are therefore in "
                "log space, see below."
            )

        if st.button("Train XGBoost Model"):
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

                st.session_state["regression_train"] = train
                st.session_state["regression_target"] = dataset_target.copy()
                st.session_state["regression_model"] = model
                # The model belongs to this dataset: changing the dataset asks
                # for a new training.
                st.session_state["regression_model_dataset"] = selected_dataset
                st.success("Model trained successfully!")

        if st.session_state.get("regression_model_dataset") == selected_dataset:
            example_feature = EXAMPLE_FEATURES[selected_dataset]
            st.markdown("---")
            st.header("3. Features Interpretation with Shapley's values.")
            st.markdown("How to use the package ?")

            st.code(
                (
                    """regression_explainer = RegressionMLExplainer(model=model, x_train=dataframe[selected_features], y_train=dataframe_target, """
                    """features=selected_features, global_explainer=True, local_explainer=True) \n"""
                    """regression_explainer.output_space  # space of the SHAP values: "identity" or "log" \n"""
                    f"""figures = regression_explainer.explain(features_to_explain=["{example_feature}"]) \n"""
                    """for fig in figures.values(): st.pyplot(fig)"""
                ),
                language="python",
            )

            regression_explainer = RegressionMLExplainer(
                model=st.session_state["regression_model"],
                x_train=st.session_state["regression_train"][feature_names],
                y_train=st.session_state["regression_target"],
                features=feature_names,
                global_explainer=False,
                local_explainer=True,
            )

            output_space = regression_explainer.output_space
            st.write(f"Detected `output_space`: `{output_space}`")
            if output_space == "log":
                st.markdown(
                    "The SHAP values of this model are in **log of the predicted count**: "
                    "`base_value + sum(SHAP values)` equals `log(prediction)`. "
                    "Contributions add up in log space, so they multiply the prediction: "
                    "a SHAP value of +0.2 multiplies it by exp(0.2) ≈ 1.22 (+22 %), "
                    "a SHAP value of -0.5 by exp(-0.5) ≈ 0.61 (-39 %)."
                )
            else:
                st.markdown(
                    "The SHAP values of this model are in **the unit of the target** "
                    "(dollars): `base_value + sum(SHAP values)` equals the prediction. "
                    "A SHAP value of +5,000 adds 5,000 dollars to the predicted charges."
                )

            st.write(
                f"Let's interprate one feature of the {selected_dataset} dataset ({example_feature})"
            )
            show_figures(
                regression_explainer.explain(features_to_explain=[example_feature])
            )

            if selected_dataset == "bike":
                st.markdown(
                    "This is the interpretation of the temp feature (continuous feature, in °C) in the bike dataset. "
                    "How to read this graph :\n"
                    " - The x-axis represents the temperature, cut into 13 groups of about 56 days (`q=\"auto\"`).\n"
                    " - The left y-axis (purple step curve) represents the mean number of rentals per day in each group. "
                    "The dashed line is the overall mean, about 4,500 rentals per day.\n"
                    " - The right y-axis (blue and orange points) represents the SHAP value of temp for each day, in log of the predicted count. "
                    "Its zero sits on the dashed line.\n\n"
                    " :violet[Observed data] : below 10 °C, about 1,700 bikes are rented per day. The mean rises with the temperature (with a small dip between 15 and 17 °C), "
                    "reaches the overall mean around 19 °C, and stays between 5,300 and 5,800 rentals from 19 °C to 30 °C. "
                    "It drops slightly on the hottest days (about 5,450 above 30.6 °C). \n\n"
                    " :orange[SHAP's] :blue[values data] : the SHAP values follow the same shape. They are negative (blue) below about 17 °C: -0.5 on average below 10 °C (the prediction is multiplied by about 0.6), "
                    "down to -0.8 on the coldest days. They are positive (orange) from 18 °C to 32 °C, "
                    "mostly between +0.1 and +0.25 (a prediction 10 % to 30 % higher). Above 30 °C they decrease again, "
                    "and are around zero beyond 33 °C.\n\n"
                    " Conclusion : the model learned what the data show: more rentals when it gets warmer, up to a plateau, "
                    "then a small drop on very hot days. The feature temp is well understood. "
                    "`correctness_features()` flags only the 17-19 °C group, where the mean (about 4,440) is just below the overall mean "
                    "while the mean SHAP value is just above zero (+0.05). "
                    "Note that atemp, the feeling temperature, carries almost the same information: the model shares the effect between both.\n"
                )
            if selected_dataset == "insurance":
                st.markdown(
                    "This is the interpretation of the smoker feature (discrete feature) in the insurance dataset. "
                    "How to read this graph :\n"
                    " - The x-axis represents the two categories of the smoker feature, no and yes.\n"
                    " - The left y-axis (purple points) represents the mean charges of each category, in dollars. "
                    "The dashed line is the overall mean, about 13,270 dollars.\n"
                    " - The right y-axis (blue and orange points) represents the SHAP value of smoker for each insured person, in dollars. "
                    "Its zero sits on the dashed line.\n\n"
                    " :violet[Observed data] : non-smokers are charged about 8,430 dollars on average, below the overall mean. "
                    "Smokers are charged about 32,050 dollars, almost four times more. \n\n"
                    " :orange[SHAP's] :blue[values data] : being a non-smoker lowers the prediction by 2,800 to 7,300 dollars (blue, about -4,860 on average). "
                    "Being a smoker raises it by 12,100 to 28,700 dollars (orange). The smokers form two clusters: "
                    "those with a BMI below 30 get about +14,700 dollars on average, those with a BMI of 30 or more about +22,500. "
                    "The model learned an interaction between smoking and BMI.\n\n"
                    " Conclusion : both observed data and understanding of the data by the model (i.e. with Shapley's values) are the same. "
                    "The feature smoker is well understood, and it is the strongest driver of the charges. "
                    "The left axis goes below zero only because both axes are centred on the dashed line.\n"
                )

            st.markdown("---")
            st.markdown("Play with the feature interpretation : ")
            col1, col2 = st.columns(2)
            with col1:
                st.session_state["regression_local_mode"] = st.checkbox(
                    "Local Mode - Explain individual predictions",
                    value=st.session_state.get("regression_local_mode", True),
                    key="regression_local_checkbox",
                )
            with col2:
                st.session_state["regression_global_mode"] = st.checkbox(
                    "Global Mode - Explain model behavior",
                    value=st.session_state.get("regression_global_mode", True),
                    key="regression_global_checkbox",
                )

            features_to_explain = feature_names
            if st.session_state["regression_local_mode"]:
                features_to_explain = st.multiselect(
                    "Select features to explain:",
                    options=feature_names,
                    default=feature_names,
                    key="regression_features_to_explain_multiselect",
                )
            q = int(
                st.slider(
                    "Select a quantile for SHAP values:",
                    min_value=5,
                    max_value=20,
                    value=10,
                )
            )

            if st.button("Explain XGBoost Model"):
                regression_explainer = RegressionMLExplainer(
                    model=st.session_state["regression_model"],
                    x_train=st.session_state["regression_train"][feature_names],
                    y_train=st.session_state["regression_target"],
                    features=feature_names,
                    global_explainer=st.session_state["regression_global_mode"],
                    local_explainer=st.session_state["regression_local_mode"],
                )

                with st.spinner("Explanation with SHAP values..."):
                    show_figures(
                        regression_explainer.explain(
                            q=q, features_to_explain=features_to_explain
                        )
                    )


if __name__ == "__main__":
    main()
