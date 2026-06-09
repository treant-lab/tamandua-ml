# ML-Based Detection Rule Generation from Threat Hunting Campaigns

## Overview

The ML-based rule generation pipeline automatically creates detection rules (YARA, Sigma, and custom ML rules) from successful threat hunting campaigns. The system analyzes hunt findings, extracts common patterns, generates optimized rules, and provides a review interface for security analysts.

## Architecture

```
┌──────────────────┐
│  Hunt Findings   │
│   (Elixir)       │
└────────┬─────────┘
         │
         v
┌──────────────────┐      ┌─────────────────┐
│ Feature Extract  │─────>│  Rule Generator │
│   (Python/ML)    │      │   (Python/ML)   │
└──────────────────┘      └────────┬────────┘
                                   │
                                   v
                          ┌─────────────────┐
                          │ Rule Optimizer  │
                          │  (Optuna/ML)    │
                          └────────┬────────┘
                                   │
                                   v
                          ┌─────────────────┐
                          │  Rule Review    │
                          │   (LiveView)    │
                          └────────┬────────┘
                                   │
                                   v
                          ┌─────────────────┐
                          │ Detection Engine│
                          │ (YARA/Sigma/ML) │
                          └─────────────────┘
```

## Components

### 1. Feature Extraction (`feature_extractor.py`)

Analyzes hunt findings and extracts common patterns:

**Process Patterns:**
- Process names and paths
- Command line patterns (generalized)
- Parent-child relationships

**Network Patterns:**
- IP addresses and domains
- Ports and protocols
- User agents

**File Patterns:**
- File paths and extensions
- File hashes (MD5, SHA1, SHA256)
- Registry keys and operations

**Behavioral Patterns:**
- API call sequences
- Registry operations
- Network behaviors

**Advanced Features:**
- Temporal patterns (time of day, intervals)
- DBSCAN clustering for similar findings
- MITRE ATT&CK technique extraction

**Usage:**
```python
from src.rule_generation import FeatureExtractor

extractor = FeatureExtractor(
    min_frequency_threshold=0.3,  # Pattern must appear in 30% of findings
    max_features=50,              # Top 50 patterns per category
    clustering_eps=0.3,           # DBSCAN epsilon
    min_cluster_size=2            # Minimum cluster size
)

features = extractor.extract(hunt_findings)
```

### 2. Rule Generation (`rule_generator.py`)

Generates detection rules from extracted features:

**YARA Rules:**
- Hash-based detection (MD5/SHA1/SHA256)
- String pattern matching (process names, paths)
- Metadata includes hunt campaign, MITRE techniques

**Sigma Rules:**
- Process creation events
- Network connection events
- Registry modification events
- Proper YAML formatting with logsource

**ML Custom Rules:**
- Behavioral sequence detection (JSON format)
- API call pattern matching
- Configurable thresholds

**Usage:**
```python
from src.rule_generation import RuleGenerator

generator = RuleGenerator()
rules = generator.generate_rules(
    features=features,
    hunt_name="APT29 PowerShell Activity",
    rule_types=["yara", "sigma", "ml_custom"]
)
```

**Example Generated YARA Rule:**
```yara
rule Hunt_APT29_PowerShell_Hashes_1 {
    meta:
        description = "Detects files from APT29 PowerShell Activity hunt campaign"
        author = "Tamandua ML Rule Generator"
        date = "2026-02-20"
        hunt_campaign = "APT29 PowerShell Activity"
        mitre_attack = "T1059.001, T1055.001"
        confidence = "0.87"

    condition:
        hash.sha256(0, filesize) == "abc123..." or
        hash.md5(0, filesize) == "def456..."
}
```

**Example Generated Sigma Rule:**
```yaml
title: APT29 PowerShell Activity - Suspicious Process Activity
id: hunt-apt29-powershell-process-1
status: experimental
description: Detects process patterns associated with APT29 hunt findings
author: Tamandua ML Rule Generator
date: 2026/02/20
tags:
  - attack.t1059.001
  - attack.execution
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    Image|endswith:
      - powershell.exe
      - pwsh.exe
    CommandLine|contains|all:
      - -enc
      - -nop
  condition: selection
falsepositives:
  - Unknown
  - Review findings to establish legitimate use cases
level: high
```

### 3. Rule Optimization (`optimizer.py`)

Uses Optuna to optimize rule parameters for maximum precision and recall:

**Optimization Goals:**
- **Precision > 95%**: Minimize false positives
- **Recall > 80%**: Maximize true positives
- **F1 Score**: Balance between precision and recall

**Hyperparameters Tuned:**
- YARA: min_string_matches, case_sensitive
- Sigma: match_all, confidence_threshold
- ML Custom: sequence_threshold, window_seconds

**Usage:**
```python
from src.rule_generation import RuleOptimizer, default_evaluator

optimizer = RuleOptimizer(
    target_precision=0.95,
    target_recall=0.80,
    n_trials=100,
    timeout=300  # 5 minutes
)

result = optimizer.optimize(
    rule=generated_rule,
    historical_data=labeled_events,
    evaluator=default_evaluator
)

print(f"Precision: {result.metrics['precision']:.2%}")
print(f"Recall: {result.metrics['recall']:.2%}")
print(f"Validation Passed: {result.validation_passed}")
```

**Optimization Process:**
1. Optuna samples hyperparameters using TPE sampler
2. Rule is evaluated on historical data with labels
3. Metrics calculated: precision, recall, F1, confusion matrix
4. Objective function penalizes failure to meet targets
5. Best parameters selected after N trials or timeout

### 4. Backend Integration (`generator.ex`)

Elixir module that orchestrates the hunt-to-rule pipeline:

**Key Functions:**
```elixir
# Generate rules from a hunt session
{:ok, rules} = Generator.generate_from_hunt(hunt_session_id)

# Approve a rule for deployment
{:ok, rule} = Generator.approve_rule(rule_id, user_id)

# Reject a rule
{:ok, _} = Generator.reject_rule(rule_id)

# Deploy to detection engine
{:ok, :deployed} = Generator.deploy_rule(rule_id)

# Start A/B test
{:ok, rule} = Generator.start_ab_test(rule_id, "variant_a", 24)

# List rules with filters
rules = Generator.list_ml_rules(%{
  approved: false,
  rule_type: "sigma",
  validation_passed: true
})
```

### 5. Review UI (`ml_rule_review_live.ex`)

Phoenix LiveView interface for reviewing and approving generated rules:

**Features:**
- **Pending Rules Tab**: Review newly generated rules
- **Approved Rules Tab**: Manage deployed rules
- **Rule Details Modal**:
  - Full rule content (YARA/Sigma/JSON)
  - Performance metrics (precision, recall, F1)
  - MITRE ATT&CK techniques
  - Confidence score visualization
  - Confusion matrix metrics
- **Actions**:
  - Approve & Deploy
  - Reject
  - Enable/Disable
  - View Details

**Accessing the UI:**
Navigate to `/ml-rules/review` in the Tamandua dashboard.

## API Endpoints

### Extract Features
```http
POST /api/v1/rule-generation/extract-features
Content-Type: application/json
Authorization: Bearer <api_key>

{
  "findings": [...],
  "min_frequency_threshold": 0.3,
  "max_features": 50
}
```

### Generate Rules
```http
POST /api/v1/rule-generation/generate
Content-Type: application/json
Authorization: Bearer <api_key>

{
  "features": {...},
  "hunt_name": "APT29 Hunt",
  "rule_types": ["yara", "sigma", "ml_custom"]
}
```

### Optimize Rule
```http
POST /api/v1/rule-generation/optimize
Content-Type: application/json
Authorization: Bearer <api_key>

{
  "rule": {...},
  "historical_data": [...],
  "target_precision": 0.95,
  "target_recall": 0.80,
  "n_trials": 100
}
```

## Database Schema

**ml_rules table:**
```sql
CREATE TABLE ml_rules (
  id UUID PRIMARY KEY,
  rule_id TEXT NOT NULL,
  rule_type TEXT NOT NULL,  -- yara, sigma, ml_custom
  name TEXT NOT NULL,
  description TEXT,
  content TEXT NOT NULL,
  severity TEXT DEFAULT 'medium',
  enabled BOOLEAN DEFAULT FALSE,
  approved BOOLEAN DEFAULT FALSE,
  approved_at TIMESTAMP,
  approved_by_id UUID REFERENCES users(id),

  -- Generation metadata
  hunt_campaign TEXT,
  hunt_session_id UUID REFERENCES hunt_sessions(id),
  finding_count INTEGER,
  confidence_score FLOAT,

  -- MITRE ATT&CK
  mitre_techniques TEXT[],
  tags TEXT[],

  -- Optimization metrics
  precision FLOAT,
  recall FLOAT,
  f1_score FLOAT,
  true_positives INTEGER,
  false_positives INTEGER,
  true_negatives INTEGER,
  false_negatives INTEGER,

  -- A/B testing
  ab_test_group TEXT,
  ab_test_start TIMESTAMP,
  ab_test_end TIMESTAMP,
  ab_test_metrics JSONB,

  -- Version control
  version INTEGER DEFAULT 1,
  parent_rule_id UUID REFERENCES ml_rules(id),

  organization_id UUID REFERENCES organizations(id),
  inserted_at TIMESTAMP,
  updated_at TIMESTAMP
);
```

## Workflow Example

### 1. Hunt Campaign Completes

Security analyst completes a threat hunt and identifies 25 suspicious PowerShell events.

### 2. Generate Rules

```elixir
# In Elixir backend
{:ok, rules} = TamanduaServer.MlRules.Generator.generate_from_hunt(
  hunt_session_id,
  rule_types: ["yara", "sigma"],
  optimize: true
)
```

This triggers:
1. Feature extraction from 25 findings
2. Rule generation (2 YARA, 3 Sigma rules created)
3. Optimization using historical data
4. Storage in `ml_rules` table with `approved: false`

### 3. Analyst Reviews Rules

Analyst navigates to ML Rule Review UI:
- Sees 5 pending rules
- Reviews first Sigma rule:
  - Precision: 96.2%
  - Recall: 84.5%
  - F1: 89.9%
  - Validation: ✓ Passed
- Clicks "Approve & Deploy"

### 4. Rule Deployment

```elixir
# Rule is deployed to detection engine
{:ok, :deployed} = Generator.deploy_rule(rule_id)
```

For Sigma rules:
1. Parsed YAML content
2. Created in `sigma_rules` table
3. Enabled for real-time detection

### 5. A/B Testing (Optional)

```elixir
# Start 24-hour A/B test
{:ok, rule} = Generator.start_ab_test(rule_id, "variant_a", 24)
```

Track performance metrics during test period.

## Performance Metrics

**Success Criteria:**
- ✅ Precision > 95%
- ✅ Recall > 80%
- ✅ F1 Score > 0.85
- ✅ False Positive Rate < 5%

**Example Optimization Results:**
```
Rule: hunt-apt29-powershell-process-1
Type: Sigma
Findings: 25 samples

Initial (unoptimized):
  Precision: 78.3%
  Recall: 92.1%
  F1: 84.7%

After 100 trials (2.3 minutes):
  Precision: 96.4%  ✅
  Recall: 84.2%     ✅
  F1: 89.9%         ✅
  Validation: PASSED
```

## Testing

### Python Tests
```bash
cd apps/tamandua_ml
pytest tests/test_rule_generation.py -v
```

### Elixir Tests
```bash
cd apps/tamandua_server
mix test test/tamandua_server/ml_rules/generator_test.exs
```

## Configuration

**Environment Variables:**
```bash
# ML Service
ML_SERVICE_URL=http://localhost:8000

# Optimization
OPTUNA_N_TRIALS=100
OPTUNA_TIMEOUT=300
TARGET_PRECISION=0.95
TARGET_RECALL=0.80
```

**Config Files:**
```elixir
# config/config.exs
config :tamandua_server,
  ml_service_url: System.get_env("ML_SERVICE_URL", "http://localhost:8000")
```

## Dependencies

**Python:**
- optuna>=3.5.0
- PyYAML>=6.0.1
- scikit-learn>=1.3.0
- numpy>=1.24.0

**Elixir:**
- HTTPoison (for ML service communication)
- Jason (for JSON encoding/decoding)
- YamlElixir (for Sigma YAML parsing)

## Troubleshooting

### Low Precision
- Increase `min_frequency_threshold` to focus on more common patterns
- Reduce `max_features` to limit pattern count
- Increase `n_trials` for optimization

### Low Recall
- Decrease `min_frequency_threshold` to capture rare patterns
- Use multiple rule types (YARA + Sigma)
- Review false negatives and add missing patterns

### Optimization Timeout
- Reduce `n_trials`
- Increase `timeout`
- Use smaller historical datasets

### ML Service Connection Errors
- Verify ML service is running: `curl http://localhost:8000/health`
- Check `ML_SERVICE_URL` configuration
- Review ML service logs

## Future Enhancements

1. **Auto-tuning**: Automatically adjust thresholds based on alert volume
2. **Federated Learning**: Share rule patterns across organizations (privacy-preserving)
3. **Drift Detection**: Monitor rule performance degradation over time
4. **Explainability**: SHAP values for why a rule was generated
5. **Multi-tenant**: Organization-specific rule customization
6. **Rule Chaining**: Combine multiple rules for complex detections

## References

- [Optuna Documentation](https://optuna.readthedocs.io/)
- [Sigma Rule Specification](https://github.com/SigmaHQ/sigma-specification)
- [YARA Documentation](https://yara.readthedocs.io/)
- [MITRE ATT&CK Framework](https://attack.mitre.org/)
