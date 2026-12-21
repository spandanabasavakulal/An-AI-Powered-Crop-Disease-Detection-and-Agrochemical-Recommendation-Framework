"""LangGraph workflow for orchestrating AgroDisease AI agents."""

from __future__ import annotations

import logging
import math
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.app.agents.farmer_assistance_agent import (
    FarmerAssistanceAgent,
    VerifiedTreatment,
    parse_verified_treatment,
)
from backend.app.services.gemini_service import GeminiService, GeminiServiceError

logger = logging.getLogger(__name__)

VALID_PREDICTION_STATUSES = frozenset({"reliable_prediction", "uncertain_prediction"})


class AgroDiseaseState(TypedDict, total=False):
    """Typed shared state passed between nodes in the AgroDisease LangGraph workflow."""

    # Inputs from EfficientNet-B0 prediction pipeline
    prediction_status: Literal["reliable_prediction", "uncertain_prediction"]
    predicted_disease: str | None
    confidence: float
    top_predictions: list[dict[str, Any]]
    warning_message: str | None

    # Optional verified treatment evidence (supplied by future retrieval/validation nodes)
    verified_treatment: VerifiedTreatment | dict[str, Any] | str | None

    # Outputs produced by Farmer Assistance Agent
    farmer_explanation: str
    is_uncertain: bool
    has_verified_treatment: bool
    treatment_guidance_delivered: bool
    agent_status: Literal["completed", "error"]
    error: str | None


def _is_valid_confidence(value: Any) -> bool:
    """Return True if value is a finite int/float (excluding bool) in [0, 100]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = float(value)
    return math.isfinite(numeric) and 0.0 <= numeric <= 100.0


def _validate_workflow_input(state: AgroDiseaseState) -> tuple[bool, str | None]:
    """Deterministically validate prediction fields in the incoming workflow state."""
    if not isinstance(state, dict):
        return False, "Invalid workflow state: expected a mapping."

    if "prediction_status" not in state:
        return False, "Missing required field: prediction_status."
    prediction_status = state.get("prediction_status")
    if not isinstance(prediction_status, str) or prediction_status not in VALID_PREDICTION_STATUSES:
        return False, "Invalid prediction_status: must be 'reliable_prediction' or 'uncertain_prediction'."

    if "confidence" not in state:
        return False, "Missing required field: confidence."
    if not _is_valid_confidence(state.get("confidence")):
        return False, "Invalid confidence: must be a finite number between 0 and 100."

    if "top_predictions" not in state:
        return False, "Missing required field: top_predictions."
    top_predictions = state.get("top_predictions")
    if not isinstance(top_predictions, list):
        return False, "Invalid top_predictions: must be a list."
    for item in top_predictions:
        if not isinstance(item, dict):
            return False, "Invalid top_predictions entry: each item must be a dictionary."
        class_name = item.get("class_name")
        item_confidence = item.get("confidence")
        if not isinstance(class_name, str) or not class_name.strip():
            return False, "Invalid top_predictions entry: class_name must be a non-empty string."
        if not _is_valid_confidence(item_confidence):
            return False, "Invalid top_predictions entry: confidence must be a finite number between 0 and 100."

    predicted_disease = state.get("predicted_disease")
    if prediction_status == "reliable_prediction":
        if not isinstance(predicted_disease, str) or not predicted_disease.strip():
            return False, "Invalid predicted_disease: reliable_prediction requires a non-empty disease name."

    warning_message = state.get("warning_message")
    if warning_message is not None and not isinstance(warning_message, str):
        return False, "Invalid warning_message: must be a string or None."

    return True, None


def _build_invalid_input_fallback() -> str:
    """Return a safe fallback message when prediction state validation fails."""
    return (
        "The disease prediction input is incomplete or invalid, so no disease diagnosis or "
        "treatment guidance can be provided. Please run the image scan again or consult a local "
        "agricultural expert."
    )


def _build_error_fallback(state: AgroDiseaseState) -> str:
    """Return a safe, non-speculative message when Gemini assistance is unavailable."""
    prediction_status = state.get("prediction_status", "uncertain_prediction")
    predicted_disease = state.get("predicted_disease")

    if (
        prediction_status != "reliable_prediction"
        or not isinstance(predicted_disease, str)
        or not predicted_disease.strip()
    ):
        return (
            "The disease prediction is uncertain and no diagnosis could be confirmed. "
            "Detailed AI assistance is currently unavailable. Please retake a clear photo of "
            "the affected leaf or consult a local agricultural expert."
        )

    return (
        f"The image screening detected '{predicted_disease.strip()}', though model confidence is "
        "not a calibrated probability. Detailed AI assistance is currently unavailable, and "
        "verified treatment guidance could not be generated right now. Please consult a local "
        "agricultural extension officer before applying any treatment."
    )


def build_agro_workflow(
    *,
    gemini_service: GeminiService | None = None,
    farmer_agent: FarmerAssistanceAgent | None = None,
):
    """Build and compile the modular AgroDisease LangGraph workflow."""
    agent = farmer_agent or FarmerAssistanceAgent(gemini_service=gemini_service)

    def farmer_assistance_node(state: AgroDiseaseState) -> AgroDiseaseState:
        is_valid, validation_error = _validate_workflow_input(state)
        if not is_valid:
            logger.warning("Rejected malformed workflow state: %s", validation_error)
            return {
                "farmer_explanation": _build_invalid_input_fallback(),
                "is_uncertain": True,
                "has_verified_treatment": False,
                "treatment_guidance_delivered": False,
                "agent_status": "error",
                "error": validation_error,
            }

        prediction_status = state["prediction_status"]
        is_uncertain = prediction_status != "reliable_prediction"
        predicted_disease = None if is_uncertain else state.get("predicted_disease")
        confidence = float(state["confidence"])
        top_predictions = state["top_predictions"]
        warning_message = state.get("warning_message")
        verified_treatment = None if is_uncertain else state.get("verified_treatment")
        has_verified_evidence = (
            (not is_uncertain) and (parse_verified_treatment(verified_treatment) is not None)
        )

        try:
            result = agent.assist(
                prediction_status=prediction_status,
                predicted_disease=predicted_disease,
                confidence=confidence,
                top_predictions=top_predictions,
                warning_message=warning_message,
                verified_treatment=verified_treatment,
            )
            return {
                "farmer_explanation": result.explanation,
                "is_uncertain": result.is_uncertain,
                "has_verified_treatment": result.has_verified_treatment,
                "treatment_guidance_delivered": result.has_verified_treatment,
                "agent_status": "completed",
                "error": None,
            }
        except GeminiServiceError as exc:
            logger.warning("Farmer Assistance Agent failed with %s", type(exc).__name__)
            return {
                "farmer_explanation": _build_error_fallback(state),
                "is_uncertain": is_uncertain,
                "has_verified_treatment": has_verified_evidence,
                "treatment_guidance_delivered": False,
                "agent_status": "error",
                "error": f"Gemini service unavailable ({type(exc).__name__}).",
            }
        except Exception as exc:
            logger.warning("Unexpected error in farmer_assistance_node: %s", type(exc).__name__)
            return {
                "farmer_explanation": _build_error_fallback(state),
                "is_uncertain": is_uncertain,
                "has_verified_treatment": has_verified_evidence,
                "treatment_guidance_delivered": False,
                "agent_status": "error",
                "error": "Unexpected agent error.",
            }

    graph = StateGraph(AgroDiseaseState)
    graph.add_node("farmer_assistance", farmer_assistance_node)
    graph.add_edge(START, "farmer_assistance")
    graph.add_edge("farmer_assistance", END)
    return graph.compile()


def run_farmer_assistance_workflow(
    state: AgroDiseaseState,
    *,
    gemini_service: GeminiService | None = None,
    farmer_agent: FarmerAssistanceAgent | None = None,
) -> AgroDiseaseState:
    """Execute the AgroDisease LangGraph workflow for a given prediction state."""
    compiled_graph = build_agro_workflow(
        gemini_service=gemini_service,
        farmer_agent=farmer_agent,
    )
    return compiled_graph.invoke(state)
