"""
FastAPI Endpoints for Federated Learning

Provides REST API for:
- Server coordination
- Client registration
- Update submission
- Model distribution
- Statistics and monitoring
"""

from typing import Dict, List, Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
import torch
import structlog

from .server import FederatedServer, FederatedConfig, ClientSelectionStrategy
from .aggregator import AggregationMethod

logger = structlog.get_logger()

router = APIRouter(prefix="/federated", tags=["federated"])

# Global server instance (singleton)
_server_instance: Optional[FederatedServer] = None


# Request/Response Models

class StartTrainingRequest(BaseModel):
    """Request to start federated training."""

    num_rounds: int = Field(default=100, ge=1, description="Number of training rounds")
    clients_per_round: int = Field(default=10, ge=1, description="Clients per round")
    min_clients: int = Field(default=5, ge=1, description="Minimum clients to proceed")
    local_epochs: int = Field(default=1, ge=1, description="Local training epochs")
    learning_rate: float = Field(default=0.001, gt=0, description="Learning rate")
    selection_strategy: str = Field(default="random", description="Client selection strategy")
    aggregation_method: str = Field(default="fedavg", description="Aggregation method")
    enable_privacy: bool = Field(default=True, description="Enable differential privacy")
    privacy_epsilon: float = Field(default=1.0, gt=0, description="Privacy budget")
    privacy_delta: float = Field(default=1e-5, gt=0, lt=1, description="Privacy delta")
    enable_attack_detection: bool = Field(default=True, description="Enable attack detection")


class RegisterClientRequest(BaseModel):
    """Request to register a client."""

    client_id: str = Field(..., description="Unique client identifier")
    metadata: Dict = Field(default_factory=dict, description="Client metadata")


class SubmitUpdateRequest(BaseModel):
    """Request to submit client update."""

    client_id: str = Field(..., description="Client identifier")
    round_number: int = Field(..., ge=1, description="Round number")
    num_samples: int = Field(..., ge=1, description="Number of training samples")
    loss: float = Field(..., description="Training loss")
    accuracy: Optional[float] = Field(None, description="Training accuracy")
    # Note: In production, parameters would be sent as binary tensor data


class SelectClientsRequest(BaseModel):
    """Request to select clients for round."""

    num_clients: int = Field(..., ge=1, description="Number of clients to select")
    strategy: str = Field(default="random", description="Selection strategy")


class AggregateRequest(BaseModel):
    """Request to aggregate round."""

    round_number: int = Field(..., ge=1, description="Round number to aggregate")


# API Endpoints


@router.post("/start")
async def start_training(
    request: StartTrainingRequest,
    background_tasks: BackgroundTasks,
) -> Dict:
    """
    Start federated training.

    Args:
        request: Training configuration
        background_tasks: FastAPI background tasks

    Returns:
        Start status and configuration
    """
    global _server_instance

    if _server_instance is not None and _server_instance.is_training:
        raise HTTPException(
            status_code=400,
            detail="Training already in progress",
        )

    try:
        # Create config
        config = FederatedConfig(
            num_rounds=request.num_rounds,
            clients_per_round=request.clients_per_round,
            min_clients=request.min_clients,
            local_epochs=request.local_epochs,
            learning_rate=request.learning_rate,
            selection_strategy=ClientSelectionStrategy(request.selection_strategy),
            aggregation_method=AggregationMethod(request.aggregation_method),
            enable_privacy=request.enable_privacy,
            privacy_epsilon=request.privacy_epsilon,
            privacy_delta=request.privacy_delta,
            enable_attack_detection=request.enable_attack_detection,
        )

        # Create model (placeholder - would load actual model)
        model = torch.nn.Linear(10, 2)  # Example model

        # Initialize server
        _server_instance = FederatedServer(model=model, config=config)

        logger.info(
            "federated_training_started",
            num_rounds=config.num_rounds,
            clients_per_round=config.clients_per_round,
        )

        return {
            "status": "started",
            "config": {
                "num_rounds": config.num_rounds,
                "clients_per_round": config.clients_per_round,
                "min_clients": config.min_clients,
                "privacy_enabled": config.enable_privacy,
                "attack_detection_enabled": config.enable_attack_detection,
            },
        }

    except Exception as e:
        logger.error("failed_to_start_training", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/register")
async def register_client(request: RegisterClientRequest) -> Dict:
    """
    Register client for federated learning.

    Args:
        request: Client registration data

    Returns:
        Registration response
    """
    global _server_instance

    if _server_instance is None:
        raise HTTPException(
            status_code=400,
            detail="Federated server not initialized",
        )

    try:
        response = _server_instance.register_client(
            client_id=request.client_id,
            metadata=request.metadata,
        )

        return response

    except Exception as e:
        logger.error("failed_to_register_client", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/submit_update")
async def submit_update(request: SubmitUpdateRequest) -> Dict:
    """
    Submit client update for current round.

    Args:
        request: Update data

    Returns:
        Submission response
    """
    global _server_instance

    if _server_instance is None:
        raise HTTPException(
            status_code=400,
            detail="Federated server not initialized",
        )

    try:
        # In production, would receive actual parameter tensors
        # For now, use dummy parameters
        parameters = _server_instance.get_global_model()

        response = await _server_instance.submit_update(
            client_id=request.client_id,
            parameters=parameters,
            num_samples=request.num_samples,
            loss=request.loss,
            accuracy=request.accuracy,
        )

        return response

    except Exception as e:
        logger.error("failed_to_submit_update", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/select_clients")
async def select_clients(request: SelectClientsRequest) -> Dict:
    """
    Select clients for current round.

    Args:
        request: Selection parameters

    Returns:
        List of selected client IDs
    """
    global _server_instance

    if _server_instance is None:
        raise HTTPException(
            status_code=400,
            detail="Federated server not initialized",
        )

    try:
        selected = _server_instance.select_clients()

        return {
            "selected_clients": selected,
            "num_selected": len(selected),
        }

    except Exception as e:
        logger.error("failed_to_select_clients", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/aggregate")
async def aggregate_round(request: AggregateRequest) -> Dict:
    """
    Aggregate client updates for round.

    Args:
        request: Round to aggregate

    Returns:
        Aggregation metrics
    """
    global _server_instance

    if _server_instance is None:
        raise HTTPException(
            status_code=400,
            detail="Federated server not initialized",
        )

    try:
        # In production, would perform actual aggregation
        # For now, return dummy metrics
        return {
            "status": "aggregated",
            "round": request.round_number,
            "average_loss": 0.5,
            "num_clients": 10,
        }

    except Exception as e:
        logger.error("failed_to_aggregate", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
async def get_status() -> Dict:
    """
    Get federated training status.

    Returns:
        Current training status
    """
    global _server_instance

    if _server_instance is None:
        return {
            "status": "not_initialized",
            "is_training": False,
        }

    return {
        "status": "training" if _server_instance.is_training else "idle",
        "is_training": _server_instance.is_training,
        "current_round": _server_instance.current_round,
        "total_clients": len(_server_instance.registered_clients),
    }


@router.get("/privacy_stats")
async def get_privacy_stats() -> Dict:
    """
    Get privacy statistics.

    Returns:
        Privacy accounting stats
    """
    global _server_instance

    if _server_instance is None or _server_instance.privacy_accountant is None:
        return {}

    try:
        stats = _server_instance.privacy_accountant.get_statistics()
        return stats

    except Exception as e:
        logger.error("failed_to_get_privacy_stats", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/security_stats")
async def get_security_stats() -> Dict:
    """
    Get security statistics.

    Returns:
        Attack detection stats
    """
    global _server_instance

    if _server_instance is None or _server_instance.attack_detector is None:
        return {}

    try:
        stats = _server_instance.attack_detector.get_statistics()
        return stats

    except Exception as e:
        logger.error("failed_to_get_security_stats", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/client_reputations")
async def get_client_reputations() -> Dict:
    """
    Get client reputation scores.

    Returns:
        Client reputations
    """
    global _server_instance

    if _server_instance is None or _server_instance.attack_detector is None:
        return {}

    try:
        reputations = _server_instance.attack_detector.get_all_reputations()
        return reputations

    except Exception as e:
        logger.error("failed_to_get_reputations", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/finalize")
async def finalize_training() -> Dict:
    """
    Finalize federated training.

    Returns:
        Training summary
    """
    global _server_instance

    if _server_instance is None:
        raise HTTPException(
            status_code=400,
            detail="Federated server not initialized",
        )

    try:
        _server_instance.is_training = False

        logger.info("federated_training_finalized")

        return {
            "status": "finalized",
            "total_rounds": _server_instance.current_round,
        }

    except Exception as e:
        logger.error("failed_to_finalize_training", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))
