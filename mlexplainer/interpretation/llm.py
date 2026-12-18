"""LLM-based text explanation generator using Qwen2.5-1.5B-Instruct.

.. warning::

   Experimental. The text depends on the model and on its sampling, and the
   options and the prompts of :class:`TextExplainerLLM` may change in a minor
   version, outside the semver guarantees of the rest of the package. Use
   :class:`~mlexplainer.interpretation.TextExplainerTemplate` for a stable,
   reproducible text.
"""

from typing import Any, ClassVar

from mlexplainer.interpretation._model_cache import (
    LLMModelCache,
    require_llm_extra,
    validate_dtype,
    validate_quantization,
)
from mlexplainer.interpretation.base import BaseTextExplainer

__all__ = ["TextExplainerLLM"]


class TextExplainerLLM(BaseTextExplainer):
    """LLM-based text explanation generator (experimental).

    .. warning::

       Experimental: the generated text is not reproducible unless
       ``temperature=0``, and the options and prompts of this class may change
       in a minor version. Check the explanations before showing them to end
       users; :class:`~mlexplainer.interpretation.TextExplainerTemplate` gives a
       stable text.

    Uses Qwen2.5-1.5B-Instruct (by default) to generate fluent, natural language
    explanations of model predictions with feature contributions.

    Requires the ``[llm]`` extra: ``pip install 'mlexplainer[llm]'``. Without it,
    the constructor raises an ImportError that says so; TextExplainerTemplate
    needs no extra dependency.

    Features:

    - Intelligent variable name reformulation (NumOfProducts → "nombre de produits")
    - Concise explanations (one sentence per factor)
    - Context-aware interpretation of feature impacts
    - Multi-language support (French and English)

    The model is loaded on the first explanation and kept in a shared, bounded
    cache (:meth:`LLMModelCache.default`).

    Attributes:
        model_name (str): HuggingFace model identifier.
        quantization (Optional[str]): Quantization strategy ('4bit', '8bit', or
            None).
        max_new_tokens (int): Maximum tokens to generate.
        temperature (float): Sampling temperature for generation (0: greedy).
        trust_remote_code (bool): Whether the model repository's own code may run.
        revision (Optional[str]): Git revision of the model repository.
        dtype (Any): dtype of the weights, or None for the default chosen from
            the hardware.
        model_cache (LLMModelCache): Cache the model is loaded into.
    """

    # System prompts per language. {n_factors} is the number of factors listed.
    SYSTEM_PROMPTS: ClassVar[dict[str, str]] = {
        "fr": """Tu es un expert en analyse prédictive. Ta mission : expliquer les prédictions d'un modèle de machine learning de manière claire et professionnelle.

Règles strictes :
- Commence TOUJOURS par "La probabilité de [cible] est de X%."
- Mentionne EXACTEMENT les {n_factors} facteurs listés, dans l'ordre
- Reformule les noms techniques en français courant SEULEMENT si c'est évident (ex: NumOfProducts → nombre de produits)
- Si le nom est ambigu ou déjà clair, garde-le TEL QUEL (ex: Geography_France → Geography_France)
- Indique clairement le sens de l'impact de chaque facteur (augmente/réduit la probabilité)
- N'exprime JAMAIS une contribution en pourcentage : seule la probabilité prédite est un pourcentage
- Une phrase d'introduction, puis au plus une phrase par facteur
- Ton professionnel mais accessible""",  # noqa: E501 - prompt text, wrapping would change what the LLM receives
        "en": """You are an expert in predictive analysis. Your mission: explain machine learning model predictions clearly and professionally.

Strict rules:
- ALWAYS start with "The probability of [target] is X%."
- Mention EXACTLY the {n_factors} factors listed, in order
- Reformulate technical names into plain English ONLY if obvious (e.g., NumOfProducts → number of products)
- If name is ambiguous or already clear, keep it AS IS (e.g., Geography_France → Geography_France)
- Clearly indicate the direction of each factor's impact (increases/decreases the probability)
- NEVER express a contribution as a percentage: only the predicted probability is a percentage
- One introductory sentence, then at most one sentence per factor
- Professional but accessible tone""",  # noqa: E501 - prompt text, wrapping would change what the LLM receives
    }

    # User prompt templates per language. Placeholders: prediction, target_name,
    # n_factors (= top_n kept for compatibility), features_section.
    USER_PROMPT_TEMPLATES: ClassVar[dict[str, str]] = {
        "fr": """Probabilité prédite : {prediction:.0%} pour "{target_name}"

Facteurs explicatifs (par ordre d'importance) :
{features_section}

Les contributions sont des valeurs SHAP brutes : leur signe donne le sens de l'impact, leur valeur absolue son importance relative. Ce ne sont PAS des pourcentages.

Génère l'explication en suivant CE FORMAT :

La probabilité de [reformuler target_name] est de {prediction:.0%}. [Puis, dans l'ordre, une phrase pour chacun des {n_factors} facteurs : reformulation + sens de l'impact.]

Exemples de reformulations (REFORMULE UNIQUEMENT SI ÉVIDENT) :
- NumOfProducts → le nombre de produits souscrits (REFORMULER)
- IsActiveMember → le statut de membre actif (REFORMULER)
- Age → l'âge du client (REFORMULER)
- Geography_France → Geography_France (GARDER TEL QUEL - pas évident)
- feature_x123 → feature_x123 (GARDER TEL QUEL - cryptique)""",  # noqa: E501 - prompt text, wrapping would change what the LLM receives
        "en": """Predicted probability: {prediction:.0%} for "{target_name}"

Explanatory factors (by importance):
{features_section}

Contributions are raw SHAP values: their sign gives the direction of the impact, their absolute value its relative importance. They are NOT percentages.

Generate the explanation following THIS FORMAT:

The probability of [reformulate target_name] is {prediction:.0%}. [Then, in order, one sentence for each of the {n_factors} factors: reformulation + direction of the impact.]

Reformulation examples (REFORMULATE ONLY IF OBVIOUS):
- NumOfProducts → the number of subscribed products (REFORMULATE)
- IsActiveMember → active member status (REFORMULATE)
- Age → customer age (REFORMULATE)
- Geography_France → Geography_France (KEEP AS IS - not obvious)
- feature_x123 → feature_x123 (KEEP AS IS - cryptic)""",  # noqa: E501 - prompt text, wrapping would change what the LLM receives
    }

    # Direction of each impact, as written in the prompt's factor list.
    IMPACT_LABELS: ClassVar[dict[str, dict[str, str]]] = {
        "fr": {
            "positive": "augmente la probabilité",
            "negative": "réduit la probabilité",
            "neutral": "sans effet",
        },
        "en": {
            "positive": "increases the probability",
            "negative": "decreases the probability",
            "neutral": "no effect",
        },
    }

    def __init__(
        self,
        language: str = "fr",
        *,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        quantization: str | None = None,  # Default None for Mac compatibility
        max_new_tokens: int = 300,
        temperature: float = 0.5,  # Balanced between coherence and creativity
        trust_remote_code: bool = False,
        revision: str | None = None,
        dtype: Any = None,
        model_cache: LLMModelCache | None = None,
    ) -> None:
        """Initialize the LLM-based text explainer.

        No model is loaded here: loading happens on the first explanation.

        Args:
            language (str): Language for explanations ('fr' or 'en'). Default: 'fr'.
            model_name (str): HuggingFace model identifier. Default:
                'Qwen/Qwen2.5-1.5B-Instruct'.
            quantization (Optional[str]): Quantization strategy ('4bit', '8bit',
                or None for full precision). Default: None. '4bit' and '8bit'
                need bitsandbytes, available on Linux only.
            max_new_tokens (int): Maximum tokens to generate. Default: 300.
            temperature (float): Sampling temperature (>= 0). Default: 0.5.
                0 switches to greedy decoding: the same input then always gives
                the same explanation.
            trust_remote_code (bool): Let transformers run the Python code shipped
                in the model repository. Default: False. **Security risk**: with
                True, loading ``model_name`` executes arbitrary code from the
                HuggingFace Hub with your privileges. Only enable it for a
                repository you trust, ideally pinned with ``revision``. The
                default model does not need it.
            revision (Optional[str]): Git revision (branch, tag or commit hash) of
                the model repository. Default: None (latest).
            dtype (Any): torch dtype of the weights, or its name ('float32',
                'bfloat16', ...); with ``quantization='4bit'``, the compute
                dtype. Default: None, chosen from the hardware when the model is
                loaded: bfloat16 on a recent CUDA GPU (Ampere and later),
                float16 on an older one and on Apple silicon (MPS), float32 on
                CPU. ``'auto'`` is refused: in transformers it means the dtype
                of the checkpoint, use None or name the dtype.
            model_cache (Optional[LLMModelCache]): Cache to load the model into.
                Default: None, the process-wide shared cache.

        Raises:
            ImportError: If the [llm] extra (transformers, torch) is not
                installed. The message gives ``pip install 'mlexplainer[llm]'``.
            ValueError: If language, quantization, temperature or dtype is
                invalid.
        """
        super().__init__(language)
        validate_quantization(quantization)
        validate_dtype(dtype)
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got: {temperature}")
        require_llm_extra()

        self.model_name = model_name
        self.quantization = quantization
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.trust_remote_code = trust_remote_code
        self.revision = revision
        self.dtype = dtype
        self.model_cache = (
            model_cache if model_cache is not None else LLMModelCache.default()
        )

    def generate_explanation(
        self,
        prediction: float,
        *,
        contributions: dict[str, float],
        values: dict[str, Any],
        top_n: int = 3,
        target_name: str | None = None,
        output_space: str | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a natural language explanation using LLM.

        Args:
            prediction (float): The model's prediction (probability).
            contributions (Dict[str, float]): Feature SHAP contributions, in the
                model's raw output space (log-odds or probability).
            values (Dict[str, Any]): Feature values (after preprocessing).
            top_n (int): Number of top contributing features to include. Default: 3.
                The prompt asks for exactly that many factors.
            target_name (Optional[str]): Human-readable name for the target variable.
            output_space (str | None): 'log_odds', 'probability' or None
                (default). Unit given to the LLM next to each contribution.
            max_new_tokens (int | None): Override ``self.max_new_tokens`` for
                this call. Default: None, the value of the constructor.
            temperature (float | None): Override ``self.temperature`` for this
                call (0: greedy). Default: None, the value of the constructor.

        Returns:
            str: Natural language explanation of the prediction.

        Raises:
            ValueError: If inputs are invalid.
            ImportError: If the model needs a dependency that is not installed.
            RuntimeError: If model loading or LLM generation fails.
        """
        output_space = self._validate_output_space(output_space)
        max_tokens = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        temperature = self.temperature if temperature is None else temperature
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got: {temperature}")

        system_prompt, user_prompt = self._build_prompts(
            prediction, contributions, values, top_n, target_name, output_space
        )

        model, tokenizer = self.model_cache.get_model(
            self.model_name,
            quantization=self.quantization,
            trust_remote_code=self.trust_remote_code,
            revision=self.revision,
            dtype=self.dtype,
        )

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            inputs = self._encode_prompt(tokenizer, messages).to(model.device)

            # temperature=0 means greedy decoding; transformers warns when a
            # temperature is passed without sampling, so it is only sent then.
            sampling: dict[str, Any] = (
                {"do_sample": True, "temperature": temperature}
                if temperature > 0
                else {"do_sample": False}
            )
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                **sampling,
            )

            # Decode only the NEW tokens (excluding the input prompt)
            input_length = inputs.input_ids.shape[1]
            generated_tokens = outputs[0][input_length:]
            raw = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        except Exception as e:
            raise RuntimeError(f"LLM generation failed: {e!s}") from e

        return self._clean_output(raw)

    @staticmethod
    def _encode_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> Any:
        """Token ids of the chat prompt, ready for ``model.generate(**inputs)``.

        The chat template is tokenized by the tokenizer itself, which adds no
        special token of its own: the template already writes the ones the
        model expects. Rendering the template as text, then tokenizing that text
        with the default ``add_special_tokens=True``, doubled the BOS token of
        the models whose template starts with it (Llama 3, Gemma).
        """
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

    def _build_prompts(
        self,
        prediction: float,
        contributions: dict[str, float],
        values: dict[str, Any],
        top_n: int,
        target_name: str | None,
        output_space: str | None = None,
    ) -> tuple[str, str]:
        """Build the (system, user) prompts sent to the LLM.

        The number of factors announced in both prompts is the number actually
        listed: ``top_n``, or fewer if there are fewer features.
        """
        if target_name is None:
            target_name = (
                "positive class" if self.language == "en" else "classe positive"
            )

        top_features = self.top_features(contributions, values=values, top_n=top_n)
        n_factors = len(top_features)
        features_section = self._format_features_section(top_features, output_space)

        system_prompt = self.SYSTEM_PROMPTS[self.language].format(n_factors=n_factors)
        user_prompt = self.USER_PROMPT_TEMPLATES[self.language].format(
            prediction=prediction,
            target_name=target_name,
            top_n=n_factors,
            n_factors=n_factors,
            features_section=features_section,
        )
        return system_prompt, user_prompt

    def _format_features_section(
        self, top_features: list, output_space: str | None = None
    ) -> str:
        """Format the features section for the LLM prompt.

        Contributions are given as signed raw SHAP values (with their unit when
        known) and an explicit direction, never as percentages.

        Args:
            top_features (list): List of feature dictionaries.
            output_space (Optional[str]): Unit of the contributions, or None.

        Returns:
            str: Formatted features section.
        """
        labels = self.IMPACT_LABELS[self.language]
        sep = " : " if self.language == "fr" else ": "
        lines = []
        for i, feature in enumerate(top_features, 1):
            contrib = self._format_contribution(feature["contribution"], output_space)
            lines.append(
                f"{i}. {feature['name']} = {feature['value']} → contribution SHAP"
                f"{sep}{contrib} ({labels[feature['impact']]})"
            )
        return "\n".join(lines)

    @staticmethod
    def _clean_output(text: str) -> str:
        """Remove chat-template leftovers from the generated text.

        - a leading 'assistant' role marker;
        - quotes wrapping the whole answer (the prompt shows the expected format);
        - a sentence fragment before the first full sentence, when the text
          starts in the middle of a sentence (lowercase first letter).
        """
        text = text.strip()
        if text.lower().startswith("assistant"):
            text = text[len("assistant") :].lstrip(" :\n").strip()

        quotes = "\"'“”«» "
        if len(text) >= 2 and text[0] in quotes and text[-1] in quotes:
            text = text.strip(quotes)

        if text and text[0].islower():
            for i in range(1, len(text)):
                if text[i].isupper() and text[:i].rstrip().endswith((".", "!", "?")):
                    text = text[i:]
                    break
        return text.strip()
