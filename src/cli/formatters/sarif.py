"""SARIF 2.1.0 output formatter for CI/CD integration."""
import json
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

# Note: We build SARIF manually to avoid external dependency
# This matches SARIF 2.1.0 spec: https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html

SARIF_SCHEMA = "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "tamandua-scan"
TOOL_VERSION = "4.0.0"
TOOL_URI = "https://github.com/treant-lab/tamandua-ml"

# Severity to SARIF level mapping
SEVERITY_TO_LEVEL = {
    'critical': 'error',
    'high': 'error',
    'medium': 'warning',
    'low': 'note',
}

# Technique ID to rule metadata
RULE_METADATA = {
    'PKL-OP-GLOBAL': {
        'name': 'Dangerous Pickle Import',
        'shortDescription': 'Pickle file contains dangerous module import via GLOBAL opcode',
        'helpUri': 'https://docs.treantlab.org/threats/pickle-code-execution',
    },
    'PKL-OP-STACK_GLOBAL': {
        'name': 'Dangerous Pickle Import (Stack)',
        'shortDescription': 'Pickle file contains dangerous module import via STACK_GLOBAL opcode',
        'helpUri': 'https://docs.treantlab.org/threats/pickle-code-execution',
    },
    'PKL-OP-INST': {
        'name': 'Dangerous Pickle INST Opcode',
        'shortDescription': 'Pickle file uses INST opcode with dangerous import',
        'helpUri': 'https://docs.treantlab.org/threats/pickle-code-execution',
    },
    'PKL-FIC-001': {
        'name': 'Fickling Safety Violation',
        'shortDescription': 'Pickle file failed fickling ML-safe allowlist check',
        'helpUri': 'https://docs.treantlab.org/threats/pickle-code-execution',
    },
    'PKL-OBF-B64': {
        'name': 'Obfuscated Pickle',
        'shortDescription': 'Base64-encoded pickle detected (obfuscation technique)',
        'helpUri': 'https://docs.treantlab.org/threats/pickle-obfuscation',
    },
    'GGUF-TMPL-001': {
        'name': 'GGUF Template Injection',
        'shortDescription': 'GGUF metadata contains Jinja2 template injection (CVE-2024-34359)',
        'helpUri': 'https://docs.treantlab.org/threats/gguf-template-injection',
    },
    'ST-META-001': {
        'name': 'Safetensors Metadata Anomaly',
        'shortDescription': 'Safetensors file has suspicious metadata',
        'helpUri': 'https://docs.treantlab.org/threats/safetensors-security',
    },
    'ONNX-EXT-001': {
        'name': 'ONNX External Reference',
        'shortDescription': 'ONNX model references external files',
        'helpUri': 'https://docs.treantlab.org/threats/onnx-external-refs',
    },
}


class SarifFormatter:
    """Format scan results as SARIF 2.1.0 for CI/CD integration."""

    def format(self, results: List) -> str:
        """Generate SARIF 2.1.0 JSON from scan results."""
        # Collect unique rules from all threats
        rules_dict: Dict[str, dict] = {}
        sarif_results: List[dict] = []

        for scan_result in results:
            for threat in scan_result.threats:
                technique_id = threat.get('technique_id', 'UNKNOWN')

                # Add rule if not seen
                if technique_id not in rules_dict:
                    rule_meta = RULE_METADATA.get(technique_id, {
                        'name': technique_id,
                        'shortDescription': threat.get('description', ''),
                        'helpUri': TOOL_URI,
                    })
                    rules_dict[technique_id] = {
                        'id': technique_id,
                        'name': rule_meta['name'],
                        'shortDescription': {'text': rule_meta['shortDescription']},
                        'helpUri': rule_meta['helpUri'],
                        'defaultConfiguration': {
                            'level': SEVERITY_TO_LEVEL.get(threat.get('severity', 'medium'), 'warning')
                        }
                    }

                # Create result
                severity = threat.get('severity', 'medium')
                sarif_results.append({
                    'ruleId': technique_id,
                    'level': SEVERITY_TO_LEVEL.get(severity, 'warning'),
                    'message': {'text': threat.get('description', 'No description')},
                    'locations': [{
                        'physicalLocation': {
                            'artifactLocation': {
                                'uri': str(scan_result.file_path),
                                'uriBaseId': '%SRCROOT%'
                            }
                        }
                    }]
                })

        # Build SARIF document
        sarif_doc = {
            '$schema': SARIF_SCHEMA,
            'version': SARIF_VERSION,
            'runs': [{
                'tool': {
                    'driver': {
                        'name': TOOL_NAME,
                        'version': TOOL_VERSION,
                        'informationUri': TOOL_URI,
                        'rules': list(rules_dict.values())
                    }
                },
                'results': sarif_results
            }]
        }

        return json.dumps(sarif_doc, indent=2)
