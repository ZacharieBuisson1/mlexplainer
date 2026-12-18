"""Base class for Machine Learning Predictors with SHAP contributions.

A predictor explains one observation at a time: its prediction, the SHAP
contribution of each feature, and the base value they add up from. The whole
computation lives here, written once for every task; subclasses only choose the
explained outputs and the layout of the result.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from pandas import DataFrame
from shap import TreeExplainer
from sklearn.pipeline import Pipeline

from mlexplainer.core._features import (
    ModelTask,
    OnUnknown,
    cast_categories,
    cast_numerics,
    check_model_task,
    check_on_unknown,
    check_probabilities,
    check_single_output,
    detect_features,
    handle_unknown,
)
from mlexplainer.core.model import (
    ClassifierModel,
    OutputSpace,
    RegressionOutputSpace,
)
from mlexplainer.core.shap import (
    ShapResult,
    compute_shap,
    explained_output_space,
)
from mlexplainer.interpretation import (
    BaseTextExplainer,
    TextExplainerLLM,
    TextExplainerTemplate,
)

_TEXT_MODES = ("template", "llm")


@dataclass(frozen=True)
class _PreparedObservation:
    """An observation ready for the model.

    Attributes:
        processed (DataFrame): One row, the model features in the model order,
            with the dtypes of ``x_train``.
        values_before (dict[str, Any]): Every input column, before the pipeline.
        values_after (dict[str, Any]): The model features, as the model gets them.
    """

    processed: DataFrame
    values_before: dict[str, Any]
    values_after: dict[str, Any]


def _native(value: Any) -> Any:
    """A numpy scalar as a Python one, for a JSON-serialisable result."""
    return value.item() if isinstance(value, np.generic) else value


def _flat_result(
    entry: dict[str, Any], prepared: _PreparedObservation
) -> dict[str, Any]:
    """Result of a single explained output: its keys at the root, then the values."""
    return {
        **entry,
        "values_before_processing": prepared.values_before,
        "values_after_processing": prepared.values_after,
    }


class BaseMLPredictor(ABC):
    """Base class for Machine Learning Predictors with SHAP contributions.

    Subclasses choose which outputs of the model they explain
    (:meth:`_explained_outputs`) and how the result is laid out
    (:meth:`_layout`); the preparation of the observation, the SHAP values, the
    rounding and the text explanations are shared.

    Attributes:
        model (ClassifierModel): The fitted model.
        x_train (DataFrame): Training data, after preprocessing: its dtypes and
            categories are those an observation is given.
        pipeline (Pipeline | None): Preprocessing applied to raw observations.
        on_unknown (str): What a category unseen in ``x_train`` triggers:
            ``"warn"``, ``"raise"`` or ``"ignore"``.
        features (list[str]): Inputs of the model, in the model order.
        numerical_features (list[str]): Numeric features.
        categorical_features (list[str]): ``category``, boolean and text features.
    """

    #: The kind of model explained: the other kind is refused at initialization.
    _model_task: ClassVar[ModelTask] = "classifier"
    #: Generator of mode="template".
    _template_class: ClassVar[type[TextExplainerTemplate]] = TextExplainerTemplate
    #: Whether mode="llm" is available: its prompts quote a probability.
    _llm_mode: ClassVar[bool] = True

    def __init__(
        self,
        model: ClassifierModel,
        *,
        x_train: DataFrame,
        pipeline: Pipeline | None = None,
        on_unknown: OnUnknown = "warn",
    ) -> None:
        """Read the features of the model and build its SHAP explainer.

        Feature names come from the model (``feature_names_in_`` for
        scikit-learn, XGBoost and LightGBM, ``feature_names_`` for CatBoost),
        else from the columns of ``x_train``. Their types come from the dtypes
        of ``x_train``.

        Args:
            model (ClassifierModel): Fitted tree model (XGBoost, LightGBM,
                CatBoost, scikit-learn forest or gradient boosting).
            x_train (DataFrame): Training data, as the model receives it (after
                the pipeline). Never modified.
            pipeline (Pipeline | None): Fitted preprocessing applied to each
                observation before the model. Its output columns are read from
                the DataFrame it returns (``set_output(transform="pandas")``),
                or from ``get_feature_names_out()`` for an array.
            on_unknown (str): For a ``category`` feature, what a value absent
                from the categories of ``x_train`` triggers: ``"warn"`` (default,
                ``UserWarning``), ``"raise"`` (``ValueError``) or ``"ignore"``.
                The model receives it as a missing value.

        Raises:
            TypeError: If ``x_train`` is not a DataFrame.
            ValueError: If ``x_train`` lacks a feature of the model, if the
                model has several outputs (multilabel, not supported), if it is
                a regressor given to a classification predictor (or the
                reverse), or if ``on_unknown`` is invalid.
        """
        if not isinstance(x_train, DataFrame):
            raise TypeError(
                f"x_train must be a pandas DataFrame, got {type(x_train).__name__}."
            )
        self.model = model
        self.x_train = x_train
        self.pipeline = pipeline
        self.on_unknown = check_on_unknown(on_unknown)

        feature_set = detect_features(model, x_train)
        self.features = feature_set.names
        self.numerical_features = feature_set.numerical
        self.categorical_features = feature_set.categorical
        self._categories = feature_set.categories
        self._numeric_dtypes = feature_set.numeric_dtypes

        check_single_output(model)
        check_model_task(model, expected=self._model_task, owner=type(self).__name__)
        self._tree_explainer = TreeExplainer(model)

    @property
    def output_space(self) -> OutputSpace | RegressionOutputSpace:
        """Unit of the contributions and of ``base_value``.

        ``"log_odds"`` for boosting (XGBoost, LightGBM, CatBoost, scikit-learn
        gradient boosting), ``"probability"`` for scikit-learn forests. A
        regressor gives ``"identity"``, ``"log"`` or ``"raw"``
        (:class:`~mlexplainer.predictors.RegressionMLPredictor`).
        """
        space = explained_output_space(self._tree_explainer)
        return "probability" if space == "probability" else "log_odds"

    # --- What subclasses decide --------------------------------------------

    @property
    @abstractmethod
    def _positive_class_only(self) -> bool:
        """For a binary model, explain only ``model.classes_[1]``."""

    @abstractmethod
    def _explained_outputs(
        self, shap_result: ShapResult, probabilities: np.ndarray
    ) -> dict[str, tuple[int, int]]:
        """Name of each explained output, with its SHAP output and proba column.

        Args:
            shap_result (ShapResult): SHAP values of the observation.
            probabilities (np.ndarray): Predictions of the observation
                (:meth:`_predictions`), shape ``(1, n_columns)``.

        Returns:
            dict[str, tuple[int, int]]: For each output, in order, its index on
            the output axis of ``shap_result`` and its column in
            ``probabilities``.
        """

    def _predictions(self, data: DataFrame) -> np.ndarray:
        """What ``prediction`` reads: ``predict_proba``, ``(n_samples, n_classes)``.

        Args:
            data (DataFrame): Prepared observations.

        Returns:
            np.ndarray: One column per output the result can quote.
        """
        return check_probabilities(self.model.predict_proba(data))

    @abstractmethod
    def _layout(
        self, entries: dict[str, dict[str, Any]], prepared: _PreparedObservation
    ) -> dict[str, Any]:
        """Assemble the result from the entry of each explained output."""

    def _text_target_names(
        self, names: list[str], target_name: str | None
    ) -> dict[str, str | None]:
        """Name of the target in the sentence of each output."""
        return dict.fromkeys(names, target_name)

    # --- Shared computation ------------------------------------------------

    def predict_with_contributions(
        self, observation: DataFrame | dict[str, Any], *, decimals: int = 4
    ) -> dict[str, Any]:
        """Predict one observation and give the SHAP contribution of each feature.

        Args:
            observation (DataFrame | dict[str, Any]): One observation: a dict
                (e.g. a JSON payload) or a one-row DataFrame, raw if the
                predictor has a pipeline, processed otherwise.
            decimals (int): Decimals of the contributions and of ``base_value``.
                Default: 4.

        Returns:
            dict[str, Any]: For each explained output, ``prediction`` (its
            probability, or the predicted value of a regressor), ``base_value``,
            ``output_space`` and ``contributions`` (feature name to SHAP value).
            ``base_value + sum(contributions)`` is the raw output of the model in
            ``output_space``. Also
            ``values_before_processing`` and ``values_after_processing``. See
            the subclasses for the layout.

        Raises:
            TypeError: If the observation is neither a dict nor a DataFrame.
            ValueError: If it does not hold one row, lacks a feature, holds a
                value that is not a number in a numeric feature, holds an
                unseen category with ``on_unknown="raise"``, or if the pipeline
                fails.
        """
        prepared = self._prepare_observation(observation)
        entries = self._explain(prepared, decimals)
        return self._layout(entries, prepared)

    def predict_with_text_explanation(
        self,
        observation: DataFrame | dict[str, Any],
        *,
        mode: Literal["template", "llm"] = "template",
        top_n: int = 3,
        language: Literal["fr", "en"] = "fr",
        target_name: str | None = None,
        feature_name_mapping: dict[str, str] | None = None,
        show_unit: bool = False,
        decimals: int = 4,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        llm: TextExplainerLLM | None = None,
    ) -> dict[str, Any]:
        """Predict one observation and explain it in a sentence.

        Args:
            observation (DataFrame | dict[str, Any]): One observation, as for
                :meth:`predict_with_contributions`.
            mode (str): ``"template"`` (default) fills a fixed sentence, with no
                extra dependency; ``"llm"`` asks a local Hugging Face model,
                which needs ``pip install "mlexplainer[llm]"``.
            top_n (int): Number of features quoted in each sentence. Default: 3.
            language (str): ``"fr"`` (default) or ``"en"``.
            target_name (str | None): Name of the target in the sentence, e.g.
                ``"churn"``. Default: "positive class" / "classe positive".
            feature_name_mapping (dict[str, str] | None): Readable name of some
                features, e.g. ``{"NumOfProducts": "number of products"}``.
            show_unit (bool): Write the unit of the contributions next to them,
                e.g. ``+0.53 (log-odds)``. Default: False, the raw value.
            decimals (int): Decimals of the contributions. Default: 4.
            max_new_tokens (int | None): Maximum length of the LLM answer, in
                tokens (``mode="llm"`` only). Default: 300.
            temperature (float | None): Sampling temperature of the LLM
                (``mode="llm"`` only). Default: 0.5.
            llm (TextExplainerLLM | None): The LLM explainer to use with
                ``mode="llm"``, configured by you: model, revision,
                quantization, dtype, generation options... It is used as is,
                and its model stays in its cache from one call to the next.
                Default: None, a :class:`~mlexplainer.interpretation.TextExplainerLLM`
                with its default model, built from ``language``,
                ``max_new_tokens`` and ``temperature``. With ``llm``, set the
                generation options on it rather than here, and give the same
                ``language``.

        Returns:
            dict[str, Any]: The result of :meth:`predict_with_contributions`,
            each output entry completed with ``explanation_text`` (str) and
            ``top_features`` (the quoted features: ``name``, ``value``,
            ``contribution`` and ``impact``).

        Raises:
            ValueError: If ``mode`` or ``language`` is invalid, if an LLM
                option (``llm``, ``max_new_tokens``, ``temperature``) is given
                with ``mode="template"``, if ``llm`` is given with
                ``max_new_tokens`` or ``temperature``, or if the language of
                ``llm`` is not ``language``.
            TypeError: If ``llm`` is not a TextExplainerLLM.
            ImportError: With ``mode="llm"``, if the ``[llm]`` extra is missing.
        """
        generator = self._text_generator(
            mode=mode,
            language=language,
            feature_name_mapping=feature_name_mapping,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            llm=llm,
        )
        prepared = self._prepare_observation(observation)
        entries = self._explain(prepared, decimals)
        targets = self._text_target_names(list(entries), target_name)
        values = prepared.values_after
        # The template applies the mapping itself; the LLM reads the readable
        # names in its prompt.
        rename = (feature_name_mapping or {}) if mode == "llm" else {}
        for name, entry in entries.items():
            contributions = entry["contributions"]
            entry["explanation_text"] = generator.generate_explanation(
                prediction=entry["prediction"],
                contributions={rename.get(f, f): v for f, v in contributions.items()},
                values={rename.get(f, f): v for f, v in values.items()},
                top_n=top_n,
                target_name=targets[name],
                output_space=entry["output_space"] if show_unit else None,
            )
            entry["top_features"] = generator.top_features(
                contributions, values=values, top_n=top_n
            )
        return self._layout(entries, prepared)

    @classmethod
    def _text_generator(
        cls,
        *,
        mode: str,
        language: str,
        feature_name_mapping: dict[str, str] | None,
        max_new_tokens: int | None,
        temperature: float | None,
        llm: TextExplainerLLM | None = None,
    ) -> BaseTextExplainer:
        """Build the text explainer of ``mode``, checking its options.

        A given ``llm`` is returned itself, never rebuilt: every option it was
        configured with, present or future, is used.
        """
        if mode not in _TEXT_MODES:
            raise ValueError(f"mode must be 'llm' or 'template', got: {mode!r}")
        if mode == "llm" and not cls._llm_mode:
            raise ValueError(
                f"mode='llm' is not available for {cls.__name__}: the prompts of "
                "TextExplainerLLM quote a probability. Use mode='template'."
            )
        llm_options = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        }
        given = [key for key, value in llm_options.items() if value is not None]
        if mode == "template":
            if llm is not None:
                given.insert(0, "llm")
            if given:
                raise ValueError(
                    f"{', '.join(given)} only apply to mode='llm', not to "
                    "mode='template'."
                )
            return cls._template_class(
                language=language, feature_name_mapping=feature_name_mapping
            )
        if llm is not None:
            return cls._given_llm(llm, language=language, given=given)
        options: dict[str, Any] = {}
        if max_new_tokens is not None:
            options["max_new_tokens"] = max_new_tokens
        if temperature is not None:
            options["temperature"] = temperature
        return TextExplainerLLM(language=language, **options)

    @staticmethod
    def _given_llm(
        llm: TextExplainerLLM, *, language: str, given: list[str]
    ) -> TextExplainerLLM:
        """Check the ``llm`` given to predict_with_text_explanation and return it.

        Its options are its own: an option also given to the predictor, or
        another language, would leave two values for one setting.
        """
        if not isinstance(llm, TextExplainerLLM):
            raise TypeError(
                f"llm must be a TextExplainerLLM, got: {type(llm).__name__}"
            )
        if given:
            names = ", ".join(given)
            raise ValueError(
                f"{names} cannot be given with llm: set "
                f"{'them' if len(given) > 1 else 'it'} on the TextExplainerLLM, "
                f"e.g. TextExplainerLLM(..., {given[0]}=...)."
            )
        if llm.language != language:
            raise ValueError(
                f"llm explains in {llm.language!r} but language={language!r}: "
                f"pass language={llm.language!r}, or build the TextExplainerLLM "
                f"with language={language!r}."
            )
        return llm

    def _explain(
        self, prepared: _PreparedObservation, decimals: int
    ) -> dict[str, dict[str, Any]]:
        """Prediction, base value and contributions of each explained output."""
        data = prepared.processed
        shap_result = compute_shap(
            self.model,
            data=data,
            positive_class_only=self._positive_class_only,
            explainer=self._tree_explainer,
        )
        probabilities = self._predictions(data)
        output_space = self.output_space
        entries: dict[str, dict[str, Any]] = {}
        for name, (k, column) in self._explained_outputs(
            shap_result, probabilities
        ).items():
            entries[name] = {
                "prediction": float(probabilities[0, column]),
                "base_value": round(float(shap_result.base_values[k]), decimals),
                "output_space": output_space,
                "contributions": {
                    str(feature): round(float(value), decimals)
                    for feature, value in zip(
                        self.features, shap_result.output(k)[0], strict=True
                    )
                },
            }
        return entries

    def _prepare_observation(
        self, observation: DataFrame | dict[str, Any]
    ) -> _PreparedObservation:
        """Turn one observation into the row the model expects.

        Steps: dict to DataFrame, pipeline, selection of the model features in
        the model order, cast of the numeric features to their dtype in
        ``x_train`` (``None`` becomes NaN, #110), recoding of the ``category``
        features with the categories of ``x_train`` (unseen values handled
        according to ``on_unknown``). The observation itself is never modified.
        """
        if isinstance(observation, dict):
            raw = DataFrame([observation])
        elif isinstance(observation, DataFrame):
            raw = observation.copy()
        else:
            raise TypeError(
                "observation must be a pandas DataFrame or a dict, got "
                f"{type(observation).__name__}."
            )
        if len(raw) != 1:
            raise ValueError(
                f"observation must contain exactly 1 row, got {len(raw)} rows."
            )
        values_before = {str(col): _native(raw[col].iloc[0]) for col in raw.columns}

        processed = raw if self.pipeline is None else self._apply_pipeline(raw)

        missing = [feature for feature in self.features if feature not in processed]
        if missing:
            raise ValueError(
                f"Processed observation is missing required features: {missing}"
            )
        processed = cast_numerics(processed[self.features], self._numeric_dtypes)
        processed, unknown = cast_categories(processed, self._categories)
        if self.pipeline is not None:
            unknown = {**self._lost_by_pipeline(raw, processed), **unknown}
        handle_unknown(unknown, self.on_unknown)

        values_after = {
            str(col): _native(processed[col].iloc[0]) for col in self.features
        }
        return _PreparedObservation(processed, values_before, values_after)

    def _apply_pipeline(self, raw: DataFrame) -> DataFrame:
        """Transform a raw observation, keeping the names of the output columns."""
        pipeline: Any = self.pipeline
        try:
            output = pipeline.transform(raw)
        except Exception as error:
            raise ValueError(f"Pipeline transformation failed: {error!s}") from error
        if isinstance(output, DataFrame):
            return output

        try:
            names = [str(name) for name in pipeline.get_feature_names_out()]
        except AttributeError as error:
            raise ValueError(
                "The pipeline returns an array without column names, and does not "
                "provide get_feature_names_out(): call "
                "pipeline.set_output(transform='pandas') so that it returns a "
                "DataFrame."
            ) from error
        array = output.toarray() if hasattr(output, "toarray") else np.asarray(output)
        if array.ndim != 2 or array.shape[1] != len(names):
            raise ValueError(
                f"The pipeline returns {array.shape} values for {len(names)} "
                "feature names (get_feature_names_out())."
            )
        return DataFrame(array, columns=names, index=raw.index)

    def _lost_by_pipeline(
        self, raw: DataFrame, processed: DataFrame
    ) -> dict[str, list[Any]]:
        """Categories the pipeline turned into NaN, as unseen values.

        A pipeline that casts to the ``category`` dtype of training turns an
        unseen value into NaN before :func:`cast_categories` sees it: a
        ``category`` feature missing after the pipeline but given before it
        (same column name) held an unseen value.
        """
        lost: dict[str, list[Any]] = {}
        for feature in self._categories:
            if feature not in raw.columns:
                continue
            if processed[feature].isna().iloc[0] and raw[feature].notna().iloc[0]:
                lost[feature] = [_native(raw[feature].iloc[0])]
        return lost
