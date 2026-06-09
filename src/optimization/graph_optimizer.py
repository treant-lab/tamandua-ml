"""
ONNX graph optimization utilities.

Provides:
- Constant folding
- Operator fusion
- Dead node elimination
- Layout optimization
"""

import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import structlog

logger = structlog.get_logger()


class ONNXGraphOptimizer:
    """
    ONNX model graph optimization.

    Applies various graph-level optimizations to improve inference performance:
    - Constant folding: Pre-compute constant operations
    - Operator fusion: Combine multiple ops into single optimized op
    - Dead node elimination: Remove unused nodes
    - Layout optimization: Optimize memory layout for target hardware
    """

    def __init__(self):
        """Initialize graph optimizer."""
        try:
            from onnxruntime import SessionOptions, GraphOptimizationLevel
            import onnx
            from onnx import optimizer

            self.SessionOptions = SessionOptions
            self.GraphOptimizationLevel = GraphOptimizationLevel
            self.onnx = onnx
            self.onnx_optimizer = optimizer

        except ImportError:
            raise ImportError(
                "onnxruntime or onnx not installed. "
                "Install with: pip install onnxruntime onnx"
            )

    def optimize(
        self,
        model_path: str,
        output_path: str,
        optimization_level: str = "all",
        optimizations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Optimize ONNX model graph.

        Args:
            model_path: Path to input ONNX model
            output_path: Path to save optimized model
            optimization_level: Optimization level ('basic', 'extended', 'all')
            optimizations: Specific optimizations to apply (if None, use level)

        Returns:
            Dictionary with optimization statistics
        """
        model_path = Path(model_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Starting graph optimization",
            model_path=str(model_path),
            output_path=str(output_path),
            optimization_level=optimization_level,
        )

        start_time = time.time()

        # Load model
        model = self.onnx.load(str(model_path))

        # Get optimization passes
        if optimizations is None:
            optimizations = self._get_optimization_passes(optimization_level)

        logger.info(f"Applying {len(optimizations)} optimization passes")

        # Apply optimizations
        optimized_model = self.onnx_optimizer.optimize(model, optimizations)

        # Save optimized model
        self.onnx.save(optimized_model, str(output_path))

        optimization_time = time.time() - start_time

        # Calculate statistics
        original_size = model_path.stat().st_size / (1024 * 1024)
        optimized_size = output_path.stat().st_size / (1024 * 1024)
        size_reduction = (1 - optimized_size / original_size) * 100

        # Count nodes
        original_nodes = len(model.graph.node)
        optimized_nodes = len(optimized_model.graph.node)
        nodes_removed = original_nodes - optimized_nodes

        results = {
            "optimization_time": optimization_time,
            "optimization_level": optimization_level,
            "optimizations_applied": optimizations,
            "original_size_mb": original_size,
            "optimized_size_mb": optimized_size,
            "size_reduction_percent": size_reduction,
            "original_nodes": original_nodes,
            "optimized_nodes": optimized_nodes,
            "nodes_removed": nodes_removed,
        }

        logger.info(
            "Graph optimization complete",
            optimization_time=f"{optimization_time:.2f}s",
            original_size=f"{original_size:.2f}MB",
            optimized_size=f"{optimized_size:.2f}MB",
            reduction=f"{size_reduction:.1f}%",
            nodes_removed=nodes_removed,
        )

        return results

    def _get_optimization_passes(self, level: str) -> List[str]:
        """
        Get list of optimization passes for given level.

        Args:
            level: Optimization level ('basic', 'extended', 'all')

        Returns:
            List of optimization pass names
        """
        # Basic optimizations (safe, always beneficial)
        basic_passes = [
            "eliminate_identity",
            "eliminate_nop_transpose",
            "eliminate_nop_pad",
            "eliminate_unused_initializer",
            "eliminate_deadend",
        ]

        # Extended optimizations (more aggressive)
        extended_passes = [
            "fuse_consecutive_transposes",
            "fuse_transpose_into_gemm",
            "fuse_add_bias_into_conv",
            "fuse_bn_into_conv",
            "extract_constant_to_initializer",
        ]

        # Advanced optimizations (most aggressive)
        advanced_passes = [
            "fuse_consecutive_squeezes",
            "fuse_consecutive_unsqueezes",
            "fuse_matmul_add_bias_into_gemm",
            "fuse_pad_into_conv",
        ]

        if level == "basic":
            return basic_passes
        elif level == "extended":
            return basic_passes + extended_passes
        elif level == "all":
            return basic_passes + extended_passes + advanced_passes
        else:
            logger.warning(f"Unknown optimization level: {level}, using 'all'")
            return basic_passes + extended_passes + advanced_passes

    def optimize_with_runtime(
        self,
        model_path: str,
        output_path: str,
        optimization_level: str = "all",
    ) -> Dict[str, Any]:
        """
        Optimize model using ONNX Runtime's built-in optimizer.

        This approach uses ONNX Runtime's session-based optimization,
        which can apply runtime-specific optimizations.

        Args:
            model_path: Path to input model
            output_path: Path to save optimized model
            optimization_level: 'basic', 'extended', or 'all'

        Returns:
            Optimization statistics
        """
        import onnxruntime as ort

        model_path = Path(model_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Starting runtime-based optimization",
            model_path=str(model_path),
            optimization_level=optimization_level,
        )

        start_time = time.time()

        # Map level to GraphOptimizationLevel
        level_map = {
            "basic": self.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": self.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": self.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }

        graph_opt_level = level_map.get(
            optimization_level,
            self.GraphOptimizationLevel.ORT_ENABLE_ALL,
        )

        # Create session options
        sess_options = self.SessionOptions()
        sess_options.graph_optimization_level = graph_opt_level
        sess_options.optimized_model_filepath = str(output_path)

        # Create session (this triggers optimization and saves model)
        _ = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        optimization_time = time.time() - start_time

        # Calculate statistics
        original_size = model_path.stat().st_size / (1024 * 1024)
        optimized_size = output_path.stat().st_size / (1024 * 1024)
        size_reduction = (1 - optimized_size / original_size) * 100

        results = {
            "optimization_time": optimization_time,
            "optimization_level": optimization_level,
            "method": "onnxruntime",
            "original_size_mb": original_size,
            "optimized_size_mb": optimized_size,
            "size_reduction_percent": size_reduction,
        }

        logger.info(
            "Runtime optimization complete",
            optimization_time=f"{optimization_time:.2f}s",
            size_reduction=f"{size_reduction:.1f}%",
        )

        return results

    def analyze_model(self, model_path: str) -> Dict[str, Any]:
        """
        Analyze ONNX model structure.

        Args:
            model_path: Path to ONNX model

        Returns:
            Model analysis results
        """
        model = self.onnx.load(str(model_path))

        # Count operators
        op_counts = {}
        for node in model.graph.node:
            op_type = node.op_type
            op_counts[op_type] = op_counts.get(op_type, 0) + 1

        # Count parameters
        total_params = 0
        for initializer in model.graph.initializer:
            dims = initializer.dims
            params = 1
            for dim in dims:
                params *= dim
            total_params += params

        # Get input/output info
        inputs = [
            {
                "name": inp.name,
                "type": inp.type.tensor_type.elem_type,
                "shape": [
                    dim.dim_value if dim.HasField("dim_value") else "dynamic"
                    for dim in inp.type.tensor_type.shape.dim
                ],
            }
            for inp in model.graph.input
        ]

        outputs = [
            {
                "name": out.name,
                "type": out.type.tensor_type.elem_type,
                "shape": [
                    dim.dim_value if dim.HasField("dim_value") else "dynamic"
                    for dim in out.type.tensor_type.shape.dim
                ],
            }
            for out in model.graph.output
        ]

        return {
            "model_path": str(model_path),
            "opset_version": model.opset_import[0].version,
            "total_nodes": len(model.graph.node),
            "total_parameters": total_params,
            "operator_counts": op_counts,
            "inputs": inputs,
            "outputs": outputs,
        }
