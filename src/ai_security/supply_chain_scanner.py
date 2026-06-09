"""
Supply chain security scanner for AI models.

Detects dependency confusion attacks, typosquatting in model names,
and other supply chain vulnerabilities in AI/ML model packages.

Key Features:
- Typosquatting detection using Levenshtein distance and homoglyph matching
- Dependency confusion detection for internal vs public package conflicts
- Model manifest scanning (requirements.txt, pyproject.toml, setup.py)
- Popular model names database for similarity matching

Example:
    scanner = SupplyChainScanner()
    matches = scanner.detect_typosquatting("metta-llama")
    # Returns: [TyposquatMatch(original_name="metta-llama", similar_to="meta-llama", ...)]
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import structlog

logger = structlog.get_logger()


@dataclass
class ConfusionFinding:
    """
    A dependency confusion vulnerability finding.

    Attributes:
        package_name: Name of the suspicious package
        internal_namespace: Detected internal namespace pattern
        public_registry: Public registry where package was found
        risk_level: Risk level (low, medium, high, critical)
        description: Human-readable description of the finding
    """

    package_name: str
    internal_namespace: str
    public_registry: str
    risk_level: str
    description: str


@dataclass
class TyposquatMatch:
    """
    A typosquatting match result.

    Attributes:
        original_name: The name being checked
        similar_to: The popular model name it's similar to
        similarity_score: Similarity score (0.0-1.0)
        match_type: Type of match (edit_distance, homoglyph, namespace)
        is_suspicious: Whether this is likely typosquatting
    """

    original_name: str
    similar_to: str
    similarity_score: float
    match_type: str
    is_suspicious: bool


@dataclass
class ScanResult:
    """
    Result of a model manifest scan.

    Attributes:
        findings: List of dependency confusion findings
        typosquat_matches: List of typosquatting matches
        risk_score: Overall risk score (0.0-1.0)
        recommendations: List of recommended actions
        scanned_files: List of files that were scanned
    """

    findings: List[ConfusionFinding]
    typosquat_matches: List[TyposquatMatch]
    risk_score: float
    recommendations: List[str]
    scanned_files: List[str] = field(default_factory=list)


@dataclass
class NamespaceResult:
    """
    Result of namespace verification.

    Attributes:
        verified: Whether the namespace is verified
        owner: Owner of the namespace
        registry: Registry where verified
        confidence: Confidence score (0.0-1.0)
    """

    verified: bool
    owner: str
    registry: str
    confidence: float


# ---------------------------------------------------------------------------
# Popular model names database
# ---------------------------------------------------------------------------

# Top HuggingFace models by downloads and major model families
POPULAR_MODELS = [
    # Meta/Facebook models
    "meta-llama",  # Namespace
    "meta-llama/Llama-2-7b",
    "meta-llama/Llama-2-13b",
    "meta-llama/Llama-2-70b",
    "meta-llama/Llama-3-8b",
    "meta-llama/Meta-Llama-3-8B",
    "meta-llama/Meta-Llama-3-70B",
    "facebook/opt-1.3b",
    "facebook/bart-large",
    # Mistral
    "mistralai/Mistral-7B-v0.1",
    "mistralai/Mixtral-8x7B-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.1",
    # Google
    "google/gemma-7b",
    "google/gemma-2b",
    "google/flan-t5-xxl",
    "google/t5-v1_1-xxl",
    "google-bert/bert-base-uncased",
    # Microsoft
    "microsoft/phi-2",
    "microsoft/phi-1_5",
    "microsoft/DialoGPT-medium",
    # OpenAI
    "openai/whisper-large-v3",
    "openai/clip-vit-large-patch14",
    "openai/gpt2",
    "openai/gpt2-xl",
    # Stability AI
    "stabilityai/stable-diffusion-xl-base-1.0",
    "stabilityai/stable-diffusion-2-1",
    "runwayml/stable-diffusion-v1-5",
    # Other popular
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-large-en-v1.5",
    "intfloat/e5-large-v2",
    "TheBloke/Llama-2-7B-GGUF",
    "TheBloke/Mistral-7B-v0.1-GGUF",
    # Model families (normalized names)
    "llama",
    "llama-2",
    "llama-3",
    "mistral",
    "mixtral",
    "gemma",
    "phi",
    "falcon",
    "mpt",
    "gpt2",
    "bert",
    "roberta",
    "t5",
    "bart",
    "whisper",
    "clip",
    "stable-diffusion",
    "sdxl",
    "qwen",
    "yi",
    "deepseek",
    "codellama",
    "starcoder",
]

# Known safe packages (well-known, verified)
SAFE_PACKAGES = {
    "numpy",
    "torch",
    "tensorflow",
    "transformers",
    "safetensors",
    "accelerate",
    "datasets",
    "tokenizers",
    "huggingface-hub",
    "onnx",
    "onnxruntime",
    "scikit-learn",
    "scipy",
    "pandas",
    "pillow",
    "opencv-python",
    "tqdm",
    "requests",
    "pyyaml",
    "protobuf",
    "sentencepiece",
    "tiktoken",
    "einops",
    "bitsandbytes",
    "peft",
    "trl",
    "wandb",
    "mlflow",
    "optuna",
    "ray",
    "fastapi",
    "uvicorn",
    "gradio",
    "streamlit",
}

# Homoglyph substitutions
HOMOGLYPHS = {
    "l": ["1", "i", "|"],
    "1": ["l", "i", "|"],
    "i": ["l", "1", "|"],
    "o": ["0"],
    "0": ["o"],
    "a": ["@", "4"],
    "e": ["3"],
    "s": ["5", "$"],
    "t": ["7", "+"],
    "b": ["8"],
    "g": ["9", "q"],
}


class SupplyChainScanner:
    """
    Scanner for AI/ML supply chain security.

    Detects:
    - Typosquatting attacks (e.g., "metta-llama" vs "meta-llama")
    - Dependency confusion (internal package names on public registries)
    - Namespace squatting variations

    Attributes:
        popular_models: List of popular model names to check against
    """

    def __init__(self, popular_models: Optional[List[str]] = None):
        """
        Initialize the supply chain scanner.

        Args:
            popular_models: Optional custom list of popular model names.
                           If None, uses built-in POPULAR_MODELS database.
        """
        self.popular_models = popular_models or POPULAR_MODELS
        self._stats = {
            "total_scans": 0,
            "typosquat_checks": 0,
            "confusion_checks": 0,
            "matches_found": 0,
        }

        logger.debug("SupplyChainScanner initialized", model_count=len(self.popular_models))

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of current statistics."""
        return dict(self._stats)

    def similarity_score(self, name1: str, name2: str) -> float:
        """
        Calculate similarity score between two names.

        Uses normalized Levenshtein distance.

        Args:
            name1: First name
            name2: Second name

        Returns:
            Similarity score (0.0-1.0), where 1.0 is identical
        """
        if not name1 or not name2:
            return 0.0

        # Normalize names
        n1 = self._normalize_name(name1)
        n2 = self._normalize_name(name2)

        if n1 == n2:
            return 1.0

        # Levenshtein distance
        distance = self._levenshtein_distance(n1, n2)
        max_len = max(len(n1), len(n2))

        if max_len == 0:
            return 1.0

        return 1.0 - (distance / max_len)

    def detect_typosquatting(self, model_name: str) -> List[TyposquatMatch]:
        """
        Detect potential typosquatting in a model name.

        Checks against popular model names for:
        - Edit distance similarity
        - Homoglyph substitutions
        - Namespace variations (-, _, no separator)

        Args:
            model_name: Model name to check

        Returns:
            List of TyposquatMatch objects for similar popular models
        """
        self._stats["total_scans"] += 1
        self._stats["typosquat_checks"] += 1

        if not model_name:
            return []

        matches = []
        normalized_name = self._normalize_name(model_name)

        for popular in self.popular_models:
            normalized_popular = self._normalize_name(popular)

            # Skip exact matches
            if normalized_name == normalized_popular:
                continue

            # Check edit distance
            score = self.similarity_score(model_name, popular)
            if score > 0.6:  # Lower threshold to catch more typosquatting
                match_type = "edit_distance"

                # Check for homoglyph
                if self._has_homoglyph_substitution(model_name, popular):
                    match_type = "homoglyph"

                # Check for namespace variation
                if self._is_namespace_variation(model_name, popular):
                    match_type = "namespace"

                is_suspicious = score > 0.85 or match_type == "homoglyph"

                matches.append(
                    TyposquatMatch(
                        original_name=model_name,
                        similar_to=popular,
                        similarity_score=round(score, 4),
                        match_type=match_type,
                        is_suspicious=is_suspicious,
                    )
                )

        # Sort by similarity score descending
        matches.sort(key=lambda m: m.similarity_score, reverse=True)

        if matches:
            self._stats["matches_found"] += len(matches)
            logger.info(
                "Typosquatting matches found",
                model_name=model_name,
                match_count=len(matches),
            )

        return matches[:10]  # Return top 10 matches

    def detect_dependency_confusion(
        self, manifest: Dict
    ) -> List[ConfusionFinding]:
        """
        Detect dependency confusion vulnerabilities.

        Checks for packages that look like internal names but may exist
        on public registries (PyPI, npm, etc.).

        Args:
            manifest: Dictionary with "dependencies" key containing package list

        Returns:
            List of ConfusionFinding objects
        """
        self._stats["total_scans"] += 1
        self._stats["confusion_checks"] += 1

        dependencies = manifest.get("dependencies", [])
        if not dependencies:
            return []

        findings = []

        # Patterns that suggest internal packages
        internal_patterns = [
            r"^internal[-_]",
            r"^private[-_]",
            r"^company[-_]",
            r"^corp[-_]",
            r"[-_]internal$",
            r"[-_]private$",
            r"^[a-z]+[-_]ml[-_]",
            r"^[a-z]+[-_]core$",
            r"^[a-z]+[-_]utils$",
            r"^[a-z]+[-_]common$",
        ]

        for dep in dependencies:
            # Normalize dependency name (remove version specifiers)
            pkg_name = self._extract_package_name(dep)

            if not pkg_name:
                continue

            # Skip known safe packages
            if pkg_name.lower() in SAFE_PACKAGES:
                continue

            # Check for internal-looking patterns
            for pattern in internal_patterns:
                if re.search(pattern, pkg_name, re.IGNORECASE):
                    findings.append(
                        ConfusionFinding(
                            package_name=pkg_name,
                            internal_namespace=self._extract_namespace(pkg_name),
                            public_registry="pypi",
                            risk_level="medium",
                            description=f"Package '{pkg_name}' matches internal naming pattern",
                        )
                    )
                    break

        return findings

    def scan_model_manifest(self, manifest_path: str) -> ScanResult:
        """
        Scan a model manifest file for supply chain issues.

        Supports:
        - requirements.txt
        - pyproject.toml
        - setup.py

        Args:
            manifest_path: Path to manifest file

        Returns:
            ScanResult with findings and recommendations
        """
        self._stats["total_scans"] += 1

        path = Path(manifest_path)

        if not path.exists():
            logger.warning("Manifest file not found", path=manifest_path)
            return ScanResult(
                findings=[],
                typosquat_matches=[],
                risk_score=0.0,
                recommendations=[],
                scanned_files=[],
            )

        # Parse manifest
        dependencies = self._parse_manifest(path)

        # Run dependency confusion check
        manifest = {"dependencies": dependencies}
        confusion_findings = self.detect_dependency_confusion(manifest)

        # Build recommendations
        recommendations = []
        if confusion_findings:
            recommendations.append(
                "Review packages with internal-looking names to ensure they're from trusted sources"
            )
            recommendations.append(
                "Consider using private package indices for internal packages"
            )

        # Calculate risk score
        risk_score = min(1.0, len(confusion_findings) * 0.2)

        logger.info(
            "Manifest scan complete",
            path=manifest_path,
            dependencies=len(dependencies),
            findings=len(confusion_findings),
            risk_score=risk_score,
        )

        return ScanResult(
            findings=confusion_findings,
            typosquat_matches=[],
            risk_score=risk_score,
            recommendations=recommendations,
            scanned_files=[manifest_path],
        )

    def check_package_namespace(self, package_name: str) -> NamespaceResult:
        """
        Verify package namespace ownership.

        Args:
            package_name: Package name to verify

        Returns:
            NamespaceResult with verification status
        """
        # Check against known safe packages
        is_safe = package_name.lower() in SAFE_PACKAGES

        # Extract namespace (e.g., "meta-llama" -> "meta")
        namespace = self._extract_namespace(package_name)

        return NamespaceResult(
            verified=is_safe,
            owner=namespace if is_safe else "unknown",
            registry="pypi" if is_safe else "unknown",
            confidence=0.95 if is_safe else 0.5,
        )

    # -------------------------------------------------------------------------
    # Private helper methods
    # -------------------------------------------------------------------------

    def _normalize_name(self, name: str) -> str:
        """Normalize a name for comparison."""
        # Lowercase
        normalized = name.lower()
        # Remove common separators
        normalized = re.sub(r"[-_./]", "", normalized)
        return normalized

    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """Calculate Levenshtein edit distance between two strings."""
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)

        if len(s2) == 0:
            return len(s1)

        previous_row = range(len(s2) + 1)

        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]

    def _has_homoglyph_substitution(self, name1: str, name2: str) -> bool:
        """Check if names differ by homoglyph substitution."""
        n1 = name1.lower()
        n2 = name2.lower()

        if len(n1) != len(n2):
            return False

        differences = 0
        for c1, c2 in zip(n1, n2):
            if c1 != c2:
                # Check if it's a homoglyph
                if c1 in HOMOGLYPHS and c2 in HOMOGLYPHS.get(c1, []):
                    differences += 1
                elif c2 in HOMOGLYPHS and c1 in HOMOGLYPHS.get(c2, []):
                    differences += 1
                else:
                    return False

        return differences > 0

    def _is_namespace_variation(self, name1: str, name2: str) -> bool:
        """Check if names are namespace variations (-, _, no sep)."""
        # Normalize both
        n1 = self._normalize_name(name1)
        n2 = self._normalize_name(name2)

        if n1 == n2:
            return True

        # Check if difference is just separator
        separators = ["-", "_", "/"]
        for sep in separators:
            if name1.replace(sep, "") == name2.replace(sep, ""):
                return True

        return False

    def _extract_package_name(self, dependency: str) -> str:
        """Extract package name from dependency string."""
        # Remove version specifiers
        name = re.split(r"[<>=!~\[\]]", dependency)[0]
        return name.strip()

    def _extract_namespace(self, package_name: str) -> str:
        """Extract namespace from package name."""
        # Split on common separators
        parts = re.split(r"[-_/]", package_name)
        if parts:
            return parts[0]
        return package_name

    def _parse_manifest(self, path: Path) -> List[str]:
        """Parse manifest file and extract dependencies."""
        dependencies = []

        try:
            content = path.read_text(encoding="utf-8")

            if path.suffix == ".txt":
                # requirements.txt format
                for line in content.splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and not line.startswith("-"):
                        pkg = self._extract_package_name(line)
                        if pkg:
                            dependencies.append(pkg)

            elif path.suffix == ".toml":
                # pyproject.toml - basic parsing
                # Look for dependencies section
                in_deps = False
                for line in content.splitlines():
                    if "dependencies" in line and "=" in line:
                        in_deps = True
                    elif in_deps and line.strip().startswith('"'):
                        # Extract package name
                        match = re.search(r'"([^"]+)"', line)
                        if match:
                            dependencies.append(match.group(1))
                    elif in_deps and line.strip().startswith("]"):
                        in_deps = False

            elif path.name == "setup.py":
                # setup.py - extract install_requires
                match = re.search(
                    r"install_requires\s*=\s*\[(.*?)\]",
                    content,
                    re.DOTALL,
                )
                if match:
                    deps_str = match.group(1)
                    for dep in re.findall(r"['\"]([^'\"]+)['\"]", deps_str):
                        pkg = self._extract_package_name(dep)
                        if pkg:
                            dependencies.append(pkg)

        except Exception as e:
            logger.warning("Failed to parse manifest", path=str(path), error=str(e))

        return dependencies
