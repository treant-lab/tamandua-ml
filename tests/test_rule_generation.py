"""
Tests for ML-based rule generation from threat hunting campaigns.
"""

import pytest
from src.rule_generation import (
    FeatureExtractor,
    RuleGenerator,
    RuleOptimizer,
    default_evaluator
)


@pytest.fixture
def sample_findings():
    """Sample hunt findings for testing."""
    return [
        {
            "timestamp": 1706000000,
            "event": {
                "process": {
                    "name": "powershell.exe",
                    "path": "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
                    "command_line": "powershell.exe -enc JABhAD0AMQAyADM=",
                    "parent_name": "cmd.exe"
                },
                "network": {
                    "dst_ip": "192.168.1.100",
                    "domain": "malicious.example.com",
                    "dst_port": 443,
                    "protocol": "https"
                },
                "file": {
                    "path": "C:\\Users\\Public\\malware.exe",
                    "hash": "d41d8cd98f00b204e9800998ecf8427e"
                },
                "registry": {
                    "operation": "write",
                    "key": "HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\Malware"
                },
                "api_calls": ["VirtualAllocEx", "WriteProcessMemory", "CreateRemoteThread"]
            },
            "is_malicious": True,
            "mitre_technique": "T1055.001"
        },
        {
            "timestamp": 1706000060,
            "event": {
                "process": {
                    "name": "powershell.exe",
                    "path": "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
                    "command_line": "powershell.exe -w hidden -nop",
                    "parent_name": "cmd.exe"
                },
                "network": {
                    "dst_ip": "192.168.1.100",
                    "domain": "malicious.example.com",
                    "dst_port": 8080,
                    "protocol": "http"
                },
                "file": {
                    "path": "C:\\Users\\Public\\payload.dll",
                    "hash": "098f6bcd4621d373cade4e832627b4f6"
                },
                "api_calls": ["OpenProcess", "VirtualAllocEx", "WriteProcessMemory"]
            },
            "is_malicious": True,
            "mitre_technique": "T1055.001"
        },
        {
            "timestamp": 1706000120,
            "event": {
                "process": {
                    "name": "explorer.exe",
                    "path": "C:\\Windows\\explorer.exe",
                    "command_line": "explorer.exe",
                    "parent_name": "userinit.exe"
                },
                "network": {
                    "dst_ip": "8.8.8.8",
                    "domain": "google.com",
                    "dst_port": 443,
                    "protocol": "https"
                }
            },
            "is_malicious": False
        }
    ]


def test_feature_extractor(sample_findings):
    """Test feature extraction from hunt findings."""
    extractor = FeatureExtractor(
        min_frequency_threshold=0.3,
        max_features=50
    )

    features = extractor.extract(sample_findings)

    # Verify basic extraction
    assert features.finding_count == 3
    assert len(features.process_names) > 0
    assert "powershell.exe" in [name for name, _ in features.process_names]

    # Verify network patterns
    assert len(features.domains) > 0
    assert "malicious.example.com" in [domain for domain, _ in features.domains]

    # Verify MITRE techniques
    assert len(features.mitre_techniques) > 0
    assert "T1055.001" in [t for t, _ in features.mitre_techniques]

    # Verify API call sequences
    assert len(features.api_call_sequences) > 0


def test_rule_generator_yara(sample_findings):
    """Test YARA rule generation."""
    extractor = FeatureExtractor()
    features = extractor.extract(sample_findings)

    generator = RuleGenerator()
    rules = generator.generate_rules(features, "Test Hunt", rule_types=["yara"])

    assert len(rules) > 0

    # Check first rule
    rule = rules[0]
    assert rule.rule_type == "yara"
    assert rule.name is not None
    assert "rule " in rule.content
    assert rule.severity in ["low", "medium", "high", "critical"]
    assert rule.confidence_score >= 0 and rule.confidence_score <= 1


def test_rule_generator_sigma(sample_findings):
    """Test Sigma rule generation."""
    extractor = FeatureExtractor()
    features = extractor.extract(sample_findings)

    generator = RuleGenerator()
    rules = generator.generate_rules(features, "Test Hunt", rule_types=["sigma"])

    assert len(rules) > 0

    # Check rule structure
    rule = rules[0]
    assert rule.rule_type == "sigma"
    assert "title:" in rule.content or "detection:" in rule.content
    assert len(rule.mitre_techniques) > 0


def test_rule_generator_ml_custom(sample_findings):
    """Test ML custom rule generation."""
    extractor = FeatureExtractor()
    features = extractor.extract(sample_findings)

    generator = RuleGenerator()
    rules = generator.generate_rules(features, "Test Hunt", rule_types=["ml_custom"])

    if len(rules) > 0:
        rule = rules[0]
        assert rule.rule_type == "ml_custom"
        assert "{" in rule.content  # Should be JSON


def test_rule_optimizer():
    """Test rule optimization using Optuna."""
    from src.rule_generation.rule_generator import GeneratedRule

    # Create a simple test rule
    test_rule = GeneratedRule(
        rule_id="test_rule_1",
        rule_type="yara",
        name="Test Rule",
        description="Test description",
        content='rule test { strings: $a = "malware" condition: any of them }',
        severity="medium",
        mitre_techniques=["T1055"],
        tags=["test"],
        metadata={},
        confidence_score=0.8
    )

    # Create mock historical data
    historical_data = [
        {"event": {"content": "malware detected here"}, "is_malicious": True},
        {"event": {"content": "malware found"}, "is_malicious": True},
        {"event": {"content": "clean file"}, "is_malicious": False},
        {"event": {"content": "legitimate software"}, "is_malicious": False},
    ]

    optimizer = RuleOptimizer(
        target_precision=0.90,
        target_recall=0.70,
        n_trials=10,  # Low for testing speed
        timeout=30
    )

    result = optimizer.optimize(test_rule, historical_data, default_evaluator)

    # Verify optimization result
    assert result.optimized_rule is not None
    assert result.metrics is not None
    assert "precision" in result.metrics
    assert "recall" in result.metrics
    assert "f1_score" in result.metrics
    assert result.best_params is not None
    assert isinstance(result.validation_passed, bool)


def test_default_evaluator():
    """Test the default rule evaluator."""
    from src.rule_generation.rule_generator import GeneratedRule

    # YARA rule test
    yara_rule = GeneratedRule(
        rule_id="test_yara",
        rule_type="yara",
        name="Test YARA",
        description="Test",
        content='rule test { strings: $a = "powershell" condition: any of them }',
        severity="medium",
        mitre_techniques=[],
        tags=[],
        metadata={}
    )

    event = {"process": {"name": "powershell.exe"}}
    params = {"min_string_matches": 1}

    # Should match because "powershell" is in the event
    assert default_evaluator(yara_rule, event, params) == True

    # Should not match
    clean_event = {"process": {"name": "notepad.exe"}}
    assert default_evaluator(yara_rule, clean_event, params) == False


def test_feature_extractor_empty():
    """Test feature extractor with empty findings."""
    extractor = FeatureExtractor()
    features = extractor.extract([])

    assert features.finding_count == 0
    assert len(features.process_names) == 0
    assert len(features.domains) == 0


def test_command_line_generalization(sample_findings):
    """Test command line pattern generalization."""
    extractor = FeatureExtractor(min_frequency_threshold=0.1)
    features = extractor.extract(sample_findings)

    # Command lines should have placeholders
    if features.command_line_patterns:
        pattern, _ = features.command_line_patterns[0]
        # Should not contain actual encoded strings
        assert "JABhAD0AMQAyADM=" not in pattern or "<" in pattern


def test_rule_versioning():
    """Test that rules can track versions."""
    from src.rule_generation.rule_generator import GeneratedRule

    rule_v1 = GeneratedRule(
        rule_id="test_rule",
        rule_type="yara",
        name="Test Rule v1",
        description="Version 1",
        content="rule test_v1 { condition: true }",
        severity="medium",
        mitre_techniques=[],
        tags=["v1"],
        metadata={"version": 1}
    )

    rule_v2 = GeneratedRule(
        rule_id="test_rule",
        rule_type="yara",
        name="Test Rule v2",
        description="Version 2",
        content="rule test_v2 { condition: true }",
        severity="high",
        mitre_techniques=[],
        tags=["v2"],
        metadata={"version": 2, "parent_version": 1}
    )

    assert rule_v1.metadata["version"] == 1
    assert rule_v2.metadata["version"] == 2
    assert rule_v2.metadata["parent_version"] == 1


def test_confidence_calculation():
    """Test confidence score calculation."""
    from src.rule_generation.rule_generator import RuleGenerator

    generator = RuleGenerator()

    # High frequency patterns should have high confidence
    high_freq_patterns = [("pattern1", 0.9), ("pattern2", 0.85), ("pattern3", 0.8)]
    confidence = generator._calculate_confidence(high_freq_patterns, 10)
    assert confidence > 0.7

    # Low frequency patterns should have lower confidence
    low_freq_patterns = [("pattern1", 0.3)]
    confidence = generator._calculate_confidence(low_freq_patterns, 10)
    assert confidence < 0.5


def test_severity_determination():
    """Test severity level determination."""
    from src.rule_generation.rule_generator import RuleGenerator
    from src.rule_generation.feature_extractor import ExtractedFeatures

    generator = RuleGenerator()

    # Critical techniques should result in high severity
    critical_features = ExtractedFeatures(
        process_names=[],
        process_paths=[],
        command_line_patterns=[],
        parent_child_relationships=[],
        ip_addresses=[],
        domains=[],
        ports=[],
        user_agents=[],
        file_paths=[],
        file_extensions=[],
        file_hashes=[],
        registry_keys=[],
        api_call_sequences=[],
        registry_operations=[],
        network_behaviors=[],
        temporal_patterns={},
        clusters=[],
        finding_count=100,
        time_range=(0, 1000),
        mitre_techniques=[("T1003.001", 1.0)]  # Credential dumping
    )

    severity = generator._determine_severity(critical_features)
    assert severity in ["critical", "high"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
