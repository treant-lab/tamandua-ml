"""
API routes for ML-based rule generation from threat hunting campaigns.
"""

from typing import List, Dict, Any
import structlog
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.api.auth import verify_api_key
from src.rule_generation import (
    FeatureExtractor,
    RuleGenerator,
    RuleOptimizer,
    default_evaluator
)

logger = structlog.get_logger()
router = APIRouter()


# Request/Response Models

class ExtractFeaturesRequest(BaseModel):
    """Request to extract features from hunt findings."""
    findings: List[Dict[str, Any]]
    min_frequency_threshold: float = Field(default=0.3, ge=0, le=1)
    max_features: int = Field(default=50, ge=1, le=200)
    clustering_eps: float = Field(default=0.3, ge=0, le=1)
    min_cluster_size: int = Field(default=2, ge=2)


class ExtractFeaturesResponse(BaseModel):
    """Response containing extracted features."""
    features: Dict[str, Any]
    finding_count: int
    extraction_time_ms: float


class GenerateRulesRequest(BaseModel):
    """Request to generate rules from features."""
    features: Dict[str, Any]
    hunt_name: str
    rule_types: List[str] = Field(default=["yara", "sigma", "ml_custom"])


class GenerateRulesResponse(BaseModel):
    """Response containing generated rules."""
    rules: List[Dict[str, Any]]
    generation_time_ms: float


class OptimizeRuleRequest(BaseModel):
    """Request to optimize a single rule."""
    rule: Dict[str, Any]
    historical_data: List[Dict[str, Any]]
    target_precision: float = Field(default=0.95, ge=0, le=1)
    target_recall: float = Field(default=0.80, ge=0, le=1)
    n_trials: int = Field(default=100, ge=10, le=500)
    timeout: int = Field(default=300, ge=30, le=1800)


class OptimizeRuleResponse(BaseModel):
    """Response containing optimized rule."""
    optimized_rule: Dict[str, Any]
    metrics: Dict[str, float]
    best_params: Dict[str, Any]
    validation_passed: bool
    optimization_time_ms: float


# Endpoints

@router.post("/extract-features", response_model=ExtractFeaturesResponse, dependencies=[Depends(verify_api_key)])
async def extract_features(request: ExtractFeaturesRequest) -> ExtractFeaturesResponse:
    """
    Extract features from hunt findings.

    Analyzes successful hunt findings and identifies common patterns
    that can be used to generate detection rules.
    """
    import time
    start = time.time()

    try:
        logger.info("Extracting features from hunt findings", count=len(request.findings))

        extractor = FeatureExtractor(
            min_frequency_threshold=request.min_frequency_threshold,
            max_features=request.max_features,
            clustering_eps=request.clustering_eps,
            min_cluster_size=request.min_cluster_size
        )

        features = extractor.extract(request.findings)

        # Convert to dict for JSON serialization
        features_dict = {
            "process_names": features.process_names,
            "process_paths": features.process_paths,
            "command_line_patterns": features.command_line_patterns,
            "parent_child_relationships": features.parent_child_relationships,
            "ip_addresses": features.ip_addresses,
            "domains": features.domains,
            "ports": features.ports,
            "user_agents": features.user_agents,
            "file_paths": features.file_paths,
            "file_extensions": features.file_extensions,
            "file_hashes": features.file_hashes,
            "registry_keys": features.registry_keys,
            "api_call_sequences": features.api_call_sequences,
            "registry_operations": features.registry_operations,
            "network_behaviors": features.network_behaviors,
            "temporal_patterns": features.temporal_patterns,
            "clusters": features.clusters,
            "finding_count": features.finding_count,
            "time_range": features.time_range,
            "mitre_techniques": features.mitre_techniques
        }

        elapsed = (time.time() - start) * 1000

        logger.info(
            "Feature extraction completed",
            finding_count=features.finding_count,
            pattern_count=len(features.process_names) + len(features.domains) + len(features.file_paths),
            time_ms=round(elapsed, 2)
        )

        return ExtractFeaturesResponse(
            features=features_dict,
            finding_count=features.finding_count,
            extraction_time_ms=elapsed
        )

    except Exception as e:
        logger.error("Feature extraction failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Feature extraction failed: {str(e)}")


@router.post("/generate", response_model=GenerateRulesResponse, dependencies=[Depends(verify_api_key)])
async def generate_rules(request: GenerateRulesRequest) -> GenerateRulesResponse:
    """
    Generate detection rules from extracted features.

    Creates YARA, Sigma, and/or custom ML rules based on the patterns
    identified in the hunt findings.
    """
    import time
    start = time.time()

    try:
        logger.info(
            "Generating rules from features",
            hunt_name=request.hunt_name,
            rule_types=request.rule_types
        )

        # Reconstruct features object
        from src.rule_generation.feature_extractor import ExtractedFeatures

        features = ExtractedFeatures(
            process_names=request.features.get("process_names", []),
            process_paths=request.features.get("process_paths", []),
            command_line_patterns=request.features.get("command_line_patterns", []),
            parent_child_relationships=request.features.get("parent_child_relationships", []),
            ip_addresses=request.features.get("ip_addresses", []),
            domains=request.features.get("domains", []),
            ports=request.features.get("ports", []),
            user_agents=request.features.get("user_agents", []),
            file_paths=request.features.get("file_paths", []),
            file_extensions=request.features.get("file_extensions", []),
            file_hashes=request.features.get("file_hashes", []),
            registry_keys=request.features.get("registry_keys", []),
            api_call_sequences=request.features.get("api_call_sequences", []),
            registry_operations=request.features.get("registry_operations", []),
            network_behaviors=request.features.get("network_behaviors", []),
            temporal_patterns=request.features.get("temporal_patterns", {}),
            clusters=request.features.get("clusters", []),
            finding_count=request.features.get("finding_count", 0),
            time_range=tuple(request.features.get("time_range", (0, 0))),
            mitre_techniques=request.features.get("mitre_techniques", [])
        )

        generator = RuleGenerator()
        rules = generator.generate_rules(features, request.hunt_name, request.rule_types)

        # Convert rules to dicts
        rules_dict = []
        for rule in rules:
            rules_dict.append({
                "rule_id": rule.rule_id,
                "rule_type": rule.rule_type,
                "name": rule.name,
                "description": rule.description,
                "content": rule.content,
                "severity": rule.severity,
                "mitre_techniques": rule.mitre_techniques,
                "tags": rule.tags,
                "metadata": rule.metadata,
                "confidence_score": rule.confidence_score,
                "created_at": rule.created_at
            })

        elapsed = (time.time() - start) * 1000

        logger.info(
            "Rule generation completed",
            rules_generated=len(rules_dict),
            time_ms=round(elapsed, 2)
        )

        return GenerateRulesResponse(
            rules=rules_dict,
            generation_time_ms=elapsed
        )

    except Exception as e:
        logger.error("Rule generation failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Rule generation failed: {str(e)}")


@router.post("/optimize", response_model=OptimizeRuleResponse, dependencies=[Depends(verify_api_key)])
async def optimize_rule(request: OptimizeRuleRequest) -> OptimizeRuleResponse:
    """
    Optimize a rule using historical data and Optuna.

    Tunes rule parameters to achieve target precision and recall metrics.
    """
    import time
    start = time.time()

    try:
        logger.info(
            "Optimizing rule",
            rule_id=request.rule.get("rule_id"),
            historical_samples=len(request.historical_data),
            target_precision=request.target_precision,
            target_recall=request.target_recall
        )

        # Reconstruct rule object
        from src.rule_generation.rule_generator import GeneratedRule

        rule = GeneratedRule(
            rule_id=request.rule.get("rule_id", ""),
            rule_type=request.rule.get("rule_type", ""),
            name=request.rule.get("name", ""),
            description=request.rule.get("description", ""),
            content=request.rule.get("content", ""),
            severity=request.rule.get("severity", "medium"),
            mitre_techniques=request.rule.get("mitre_techniques", []),
            tags=request.rule.get("tags", []),
            metadata=request.rule.get("metadata", {}),
            confidence_score=request.rule.get("confidence_score", 0.0),
            created_at=request.rule.get("created_at", "")
        )

        optimizer = RuleOptimizer(
            target_precision=request.target_precision,
            target_recall=request.target_recall,
            n_trials=request.n_trials,
            timeout=request.timeout
        )

        # Use default evaluator (in production, would use actual detection engine)
        result = optimizer.optimize(rule, request.historical_data, default_evaluator)

        # Convert optimized rule to dict
        optimized_dict = {
            "rule_id": result.optimized_rule.rule_id,
            "rule_type": result.optimized_rule.rule_type,
            "name": result.optimized_rule.name,
            "description": result.optimized_rule.description,
            "content": result.optimized_rule.content,
            "severity": result.optimized_rule.severity,
            "mitre_techniques": result.optimized_rule.mitre_techniques,
            "tags": result.optimized_rule.tags,
            "metadata": {
                **result.optimized_rule.metadata,
                "precision": result.metrics.get("precision"),
                "recall": result.metrics.get("recall"),
                "f1_score": result.metrics.get("f1_score"),
                "true_positives": result.metrics.get("true_positives"),
                "false_positives": result.metrics.get("false_positives"),
                "true_negatives": result.metrics.get("true_negatives"),
                "false_negatives": result.metrics.get("false_negatives"),
                "optimized_params": result.best_params,
                "validation_passed": result.validation_passed
            },
            "confidence_score": result.optimized_rule.confidence_score,
            "created_at": result.optimized_rule.created_at
        }

        elapsed = (time.time() - start) * 1000

        logger.info(
            "Rule optimization completed",
            rule_id=rule.rule_id,
            precision=round(result.metrics.get("precision", 0), 4),
            recall=round(result.metrics.get("recall", 0), 4),
            validation_passed=result.validation_passed,
            time_ms=round(elapsed, 2)
        )

        return OptimizeRuleResponse(
            optimized_rule=optimized_dict,
            metrics=result.metrics,
            best_params=result.best_params,
            validation_passed=result.validation_passed,
            optimization_time_ms=elapsed
        )

    except Exception as e:
        logger.error("Rule optimization failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Rule optimization failed: {str(e)}")


@router.get("/health")
async def health_check():
    """Health check for rule generation service."""
    return {
        "status": "healthy",
        "service": "rule_generation",
        "features": ["extract", "generate", "optimize"]
    }
