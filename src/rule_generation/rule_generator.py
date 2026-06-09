"""
Detection rule generation from extracted features.

Generates YARA, Sigma, and ML-based detection rules from extracted patterns.
"""

import re
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Literal
from datetime import datetime
import structlog

from .feature_extractor import ExtractedFeatures

logger = structlog.get_logger()


@dataclass
class GeneratedRule:
    """A generated detection rule."""

    rule_id: str
    rule_type: Literal["yara", "sigma", "ml_custom"]
    name: str
    description: str
    content: str  # YARA/Sigma/JSON content
    severity: Literal["low", "medium", "high", "critical"]
    mitre_techniques: List[str]
    tags: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence_score: float = 0.0  # 0-1, how confident we are in this rule
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class RuleGenerator:
    """
    Generates detection rules from extracted features.

    Supports YARA (file-based), Sigma (behavior-based), and custom ML rules.
    """

    def __init__(self):
        self.rule_counter = 0

    def generate_rules(
        self,
        features: ExtractedFeatures,
        hunt_name: str,
        rule_types: List[str] = None
    ) -> List[GeneratedRule]:
        """
        Generate detection rules from extracted features.

        Args:
            features: Extracted features from hunt findings
            hunt_name: Name of the hunt campaign
            rule_types: Types of rules to generate (yara, sigma, ml_custom)

        Returns:
            List of generated rules
        """
        if rule_types is None:
            rule_types = ["yara", "sigma", "ml_custom"]

        logger.info(
            "Generating rules from hunt findings",
            hunt_name=hunt_name,
            rule_types=rule_types,
            findings=features.finding_count
        )

        rules = []

        if "yara" in rule_types:
            rules.extend(self._generate_yara_rules(features, hunt_name))

        if "sigma" in rule_types:
            rules.extend(self._generate_sigma_rules(features, hunt_name))

        if "ml_custom" in rule_types:
            rules.extend(self._generate_ml_rules(features, hunt_name))

        logger.info("Rule generation completed", rules_generated=len(rules))

        return rules

    def _generate_yara_rules(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> List[GeneratedRule]:
        """Generate YARA rules for file-based detection."""
        rules = []

        # Generate rule from file hash patterns
        if features.file_hashes:
            rule = self._create_yara_hash_rule(features, hunt_name)
            if rule:
                rules.append(rule)

        # Generate rule from string patterns (command lines, paths)
        if features.command_line_patterns or features.file_paths:
            rule = self._create_yara_string_rule(features, hunt_name)
            if rule:
                rules.append(rule)

        return rules

    def _create_yara_hash_rule(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> Optional[GeneratedRule]:
        """Create YARA rule based on file hashes."""
        if not features.file_hashes:
            return None

        self.rule_counter += 1
        rule_name = f"Hunt_{self._sanitize_name(hunt_name)}_Hashes_{self.rule_counter}"

        # Build YARA rule
        yara_content = f'''rule {rule_name} {{
    meta:
        description = "Detects files from {hunt_name} hunt campaign"
        author = "Tamandua ML Rule Generator"
        date = "{datetime.utcnow().strftime('%Y-%m-%d')}"
        hunt_campaign = "{hunt_name}"
        confidence = "{self._calculate_confidence(features.file_hashes, features.finding_count):.2f}"
'''

        # Add MITRE techniques if available
        if features.mitre_techniques:
            techniques = [t[0] for t in features.mitre_techniques[:3]]
            yara_content += f'        mitre_attack = "{", ".join(techniques)}"\n'

        yara_content += '\n    condition:\n'

        # Add hash conditions (limit to top 20 to avoid huge rules)
        hashes = features.file_hashes[:20]
        if hashes:
            yara_content += '        // File hash matches\n'
            hash_conditions = []
            for i, (hash_val, freq) in enumerate(hashes):
                if len(hash_val) == 32:  # MD5
                    hash_conditions.append(f'hash.md5(0, filesize) == "{hash_val.lower()}"')
                elif len(hash_val) == 40:  # SHA1
                    hash_conditions.append(f'hash.sha1(0, filesize) == "{hash_val.lower()}"')
                elif len(hash_val) == 64:  # SHA256
                    hash_conditions.append(f'hash.sha256(0, filesize) == "{hash_val.lower()}"')

            if hash_conditions:
                yara_content += '        (' + ' or\n         '.join(hash_conditions) + ')\n'

        yara_content += '}\n'

        # Determine severity based on MITRE techniques and frequency
        severity = self._determine_severity(features)

        return GeneratedRule(
            rule_id=rule_name.lower(),
            rule_type="yara",
            name=rule_name,
            description=f"Detects files associated with {hunt_name} hunt findings (hash-based)",
            content=yara_content,
            severity=severity,
            mitre_techniques=[t[0] for t in features.mitre_techniques],
            tags=["hunt-generated", hunt_name.lower().replace(" ", "_")],
            metadata={
                "hunt_name": hunt_name,
                "finding_count": features.finding_count,
                "hash_count": len(features.file_hashes)
            },
            confidence_score=self._calculate_confidence(features.file_hashes, features.finding_count)
        )

    def _create_yara_string_rule(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> Optional[GeneratedRule]:
        """Create YARA rule based on string patterns."""
        self.rule_counter += 1
        rule_name = f"Hunt_{self._sanitize_name(hunt_name)}_Strings_{self.rule_counter}"

        strings_section = []
        condition_parts = []

        # Add command line patterns
        for i, (pattern, freq) in enumerate(features.command_line_patterns[:10]):
            # Extract key parts (ignore placeholders)
            key_parts = [p for p in pattern.split() if not p.startswith('<')]
            if key_parts:
                string_val = ' '.join(key_parts[:3])  # Take first 3 words
                strings_section.append(f'        $cmd_{i} = "{string_val}" nocase wide ascii')

        # Add file path patterns
        for i, (path, freq) in enumerate(features.file_paths[:10]):
            # Extract directory or filename
            if '\\' in path or '/' in path:
                parts = re.split(r'[/\\]', path)
                interesting_parts = [p for p in parts if p and not re.match(r'^[A-Z]:$', p)]
                if interesting_parts:
                    strings_section.append(f'        $path_{i} = "{interesting_parts[-1]}" nocase wide ascii')

        if not strings_section:
            return None

        # Build YARA rule
        yara_content = f'''rule {rule_name} {{
    meta:
        description = "Detects behavior patterns from {hunt_name} hunt campaign"
        author = "Tamandua ML Rule Generator"
        date = "{datetime.utcnow().strftime('%Y-%m-%d')}"
        hunt_campaign = "{hunt_name}"
'''

        if features.mitre_techniques:
            techniques = [t[0] for t in features.mitre_techniques[:3]]
            yara_content += f'        mitre_attack = "{", ".join(techniques)}"\n'

        yara_content += '\n    strings:\n'
        yara_content += '\n'.join(strings_section) + '\n'
        yara_content += '\n    condition:\n'
        yara_content += '        any of them\n'
        yara_content += '}\n'

        severity = self._determine_severity(features)

        return GeneratedRule(
            rule_id=rule_name.lower(),
            rule_type="yara",
            name=rule_name,
            description=f"Detects string patterns associated with {hunt_name} hunt findings",
            content=yara_content,
            severity=severity,
            mitre_techniques=[t[0] for t in features.mitre_techniques],
            tags=["hunt-generated", "behavioral", hunt_name.lower().replace(" ", "_")],
            metadata={
                "hunt_name": hunt_name,
                "finding_count": features.finding_count
            },
            confidence_score=self._calculate_confidence(
                features.command_line_patterns + features.file_paths,
                features.finding_count
            )
        )

    def _generate_sigma_rules(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> List[GeneratedRule]:
        """Generate Sigma rules for behavioral detection."""
        rules = []

        # Generate process creation rule
        if features.process_names or features.command_line_patterns:
            rule = self._create_sigma_process_rule(features, hunt_name)
            if rule:
                rules.append(rule)

        # Generate network rule
        if features.domains or features.ip_addresses:
            rule = self._create_sigma_network_rule(features, hunt_name)
            if rule:
                rules.append(rule)

        # Generate registry rule
        if features.registry_keys or features.registry_operations:
            rule = self._create_sigma_registry_rule(features, hunt_name)
            if rule:
                rules.append(rule)

        return rules

    def _create_sigma_process_rule(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> Optional[GeneratedRule]:
        """Create Sigma rule for process creation events."""
        if not (features.process_names or features.command_line_patterns):
            return None

        self.rule_counter += 1
        rule_id = f"hunt-{self._sanitize_name(hunt_name).lower()}-process-{self.rule_counter}"

        detection_section = {"selection": {}}

        # Add process names
        if features.process_names:
            process_list = [name for name, freq in features.process_names[:5]]
            if len(process_list) == 1:
                detection_section["selection"]["Image|endswith"] = process_list[0]
            else:
                detection_section["selection"]["Image|endswith"] = process_list

        # Add command line patterns
        if features.command_line_patterns:
            cmd_patterns = []
            for pattern, freq in features.command_line_patterns[:3]:
                # Extract non-placeholder parts
                parts = [p for p in pattern.split() if not p.startswith('<')]
                if parts:
                    cmd_patterns.append(' '.join(parts))

            if cmd_patterns:
                if len(cmd_patterns) == 1:
                    detection_section["selection"]["CommandLine|contains"] = cmd_patterns[0]
                else:
                    detection_section["selection"]["CommandLine|contains|all"] = cmd_patterns

        detection_section["condition"] = "selection"

        # Build Sigma YAML
        sigma_dict = {
            "title": f"{hunt_name} - Suspicious Process Activity",
            "id": rule_id,
            "status": "experimental",
            "description": f"Detects process patterns associated with {hunt_name} hunt findings",
            "author": "Tamandua ML Rule Generator",
            "date": datetime.utcnow().strftime("%Y/%m/%d"),
            "tags": [f"attack.{t[0].lower()}" for t in features.mitre_techniques[:3]],
            "logsource": {
                "category": "process_creation",
                "product": "windows"
            },
            "detection": detection_section,
            "falsepositives": [
                "Unknown",
                "Review findings to establish legitimate use cases"
            ],
            "level": self._sigma_severity(self._determine_severity(features))
        }

        # Convert to YAML string
        import yaml
        sigma_content = yaml.dump(sigma_dict, default_flow_style=False, sort_keys=False)

        severity = self._determine_severity(features)

        return GeneratedRule(
            rule_id=rule_id,
            rule_type="sigma",
            name=sigma_dict["title"],
            description=sigma_dict["description"],
            content=sigma_content,
            severity=severity,
            mitre_techniques=[t[0] for t in features.mitre_techniques],
            tags=["hunt-generated", "process", hunt_name.lower().replace(" ", "_")],
            metadata={
                "hunt_name": hunt_name,
                "finding_count": features.finding_count
            },
            confidence_score=self._calculate_confidence(
                features.process_names + features.command_line_patterns,
                features.finding_count
            )
        )

    def _create_sigma_network_rule(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> Optional[GeneratedRule]:
        """Create Sigma rule for network events."""
        if not (features.domains or features.ip_addresses):
            return None

        self.rule_counter += 1
        rule_id = f"hunt-{self._sanitize_name(hunt_name).lower()}-network-{self.rule_counter}"

        detection_section = {"selection": {}}

        # Add domains
        if features.domains:
            domain_list = [domain for domain, freq in features.domains[:10]]
            if len(domain_list) == 1:
                detection_section["selection"]["DestinationHostname"] = domain_list[0]
            else:
                detection_section["selection"]["DestinationHostname"] = domain_list

        # Add IPs
        if features.ip_addresses:
            ip_list = [ip for ip, freq in features.ip_addresses[:10]]
            if ip_list:
                detection_section["selection"]["DestinationIp"] = ip_list

        detection_section["condition"] = "selection"

        sigma_dict = {
            "title": f"{hunt_name} - Suspicious Network Activity",
            "id": rule_id,
            "status": "experimental",
            "description": f"Detects network patterns associated with {hunt_name} hunt findings",
            "author": "Tamandua ML Rule Generator",
            "date": datetime.utcnow().strftime("%Y/%m/%d"),
            "tags": [f"attack.{t[0].lower()}" for t in features.mitre_techniques[:3]],
            "logsource": {
                "category": "network_connection",
                "product": "windows"
            },
            "detection": detection_section,
            "falsepositives": [
                "Legitimate network connections",
                "Review destination reputation"
            ],
            "level": self._sigma_severity(self._determine_severity(features))
        }

        import yaml
        sigma_content = yaml.dump(sigma_dict, default_flow_style=False, sort_keys=False)

        severity = self._determine_severity(features)

        return GeneratedRule(
            rule_id=rule_id,
            rule_type="sigma",
            name=sigma_dict["title"],
            description=sigma_dict["description"],
            content=sigma_content,
            severity=severity,
            mitre_techniques=[t[0] for t in features.mitre_techniques],
            tags=["hunt-generated", "network", hunt_name.lower().replace(" ", "_")],
            metadata={
                "hunt_name": hunt_name,
                "finding_count": features.finding_count
            },
            confidence_score=self._calculate_confidence(
                features.domains + features.ip_addresses,
                features.finding_count
            )
        )

    def _create_sigma_registry_rule(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> Optional[GeneratedRule]:
        """Create Sigma rule for registry events."""
        if not (features.registry_keys or features.registry_operations):
            return None

        self.rule_counter += 1
        rule_id = f"hunt-{self._sanitize_name(hunt_name).lower()}-registry-{self.rule_counter}"

        detection_section = {"selection": {}}

        # Add registry keys
        if features.registry_keys:
            key_list = [key for key, freq in features.registry_keys[:10]]
            if len(key_list) == 1:
                detection_section["selection"]["TargetObject|contains"] = key_list[0]
            else:
                detection_section["selection"]["TargetObject|contains"] = key_list

        detection_section["condition"] = "selection"

        sigma_dict = {
            "title": f"{hunt_name} - Suspicious Registry Activity",
            "id": rule_id,
            "status": "experimental",
            "description": f"Detects registry patterns associated with {hunt_name} hunt findings",
            "author": "Tamandua ML Rule Generator",
            "date": datetime.utcnow().strftime("%Y/%m/%d"),
            "tags": [f"attack.{t[0].lower()}" for t in features.mitre_techniques[:3]],
            "logsource": {
                "category": "registry_event",
                "product": "windows"
            },
            "detection": detection_section,
            "falsepositives": [
                "Legitimate software installations",
                "System configuration changes"
            ],
            "level": self._sigma_severity(self._determine_severity(features))
        }

        import yaml
        sigma_content = yaml.dump(sigma_dict, default_flow_style=False, sort_keys=False)

        severity = self._determine_severity(features)

        return GeneratedRule(
            rule_id=rule_id,
            rule_type="sigma",
            name=sigma_dict["title"],
            description=sigma_dict["description"],
            content=sigma_content,
            severity=severity,
            mitre_techniques=[t[0] for t in features.mitre_techniques],
            tags=["hunt-generated", "registry", hunt_name.lower().replace(" ", "_")],
            metadata={
                "hunt_name": hunt_name,
                "finding_count": features.finding_count
            },
            confidence_score=self._calculate_confidence(
                features.registry_keys,
                features.finding_count
            )
        )

    def _generate_ml_rules(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> List[GeneratedRule]:
        """Generate custom ML-based detection rules."""
        rules = []

        # Generate behavioral sequence rule
        if features.api_call_sequences:
            rule = self._create_ml_behavioral_rule(features, hunt_name)
            if rule:
                rules.append(rule)

        return rules

    def _create_ml_behavioral_rule(
        self, features: ExtractedFeatures, hunt_name: str
    ) -> Optional[GeneratedRule]:
        """Create custom ML rule for behavioral sequences."""
        if not features.api_call_sequences:
            return None

        self.rule_counter += 1
        rule_id = f"ml-hunt-{self._sanitize_name(hunt_name).lower()}-{self.rule_counter}"

        # Build ML rule as JSON
        ml_rule = {
            "rule_id": rule_id,
            "rule_type": "behavioral_sequence",
            "patterns": [
                {
                    "sequence": seq,
                    "confidence": freq,
                    "window_seconds": 30
                }
                for seq, freq in features.api_call_sequences[:10]
            ],
            "threshold": 0.7,
            "mitre_techniques": [t[0] for t in features.mitre_techniques]
        }

        ml_content = json.dumps(ml_rule, indent=2)

        severity = self._determine_severity(features)

        return GeneratedRule(
            rule_id=rule_id,
            rule_type="ml_custom",
            name=f"{hunt_name} - Behavioral Sequence Detection",
            description=f"ML-based behavioral sequence detection for {hunt_name}",
            content=ml_content,
            severity=severity,
            mitre_techniques=[t[0] for t in features.mitre_techniques],
            tags=["hunt-generated", "ml", "behavioral", hunt_name.lower().replace(" ", "_")],
            metadata={
                "hunt_name": hunt_name,
                "finding_count": features.finding_count,
                "sequence_count": len(features.api_call_sequences)
            },
            confidence_score=self._calculate_confidence(
                features.api_call_sequences,
                features.finding_count
            )
        )

    def _sanitize_name(self, name: str) -> str:
        """Sanitize hunt name for use in rule names."""
        return re.sub(r'[^a-zA-Z0-9_]', '_', name)

    def _calculate_confidence(self, patterns: List[tuple], total_findings: int) -> float:
        """Calculate confidence score for a rule based on pattern frequency."""
        if not patterns or total_findings == 0:
            return 0.0

        # Average frequency of patterns
        avg_freq = sum(freq for _, freq in patterns) / len(patterns)

        # Boost confidence if we have multiple patterns
        pattern_boost = min(len(patterns) / 10.0, 1.0)

        # Combine
        confidence = (avg_freq * 0.7) + (pattern_boost * 0.3)

        return min(confidence, 1.0)

    def _determine_severity(self, features: ExtractedFeatures) -> str:
        """Determine rule severity based on MITRE techniques and patterns."""
        # Check for critical MITRE techniques
        critical_techniques = {"T1003", "T1055", "T1486", "T1490"}  # Cred dump, injection, ransomware
        high_techniques = {"T1059", "T1547", "T1562"}  # Execution, persistence, defense evasion

        for technique, _ in features.mitre_techniques:
            technique_prefix = technique.split('.')[0]
            if technique_prefix in critical_techniques:
                return "critical"
            if technique_prefix in high_techniques:
                return "high"

        # Check finding count
        if features.finding_count > 50:
            return "high"
        elif features.finding_count > 20:
            return "medium"
        else:
            return "low"

    def _sigma_severity(self, severity: str) -> str:
        """Convert internal severity to Sigma level."""
        mapping = {
            "critical": "critical",
            "high": "high",
            "medium": "medium",
            "low": "low"
        }
        return mapping.get(severity, "medium")
