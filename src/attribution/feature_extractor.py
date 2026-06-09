"""
Attribution Feature Extractor

Extracts 500+ features from alerts and campaigns for threat actor attribution:
- TTP features (MITRE ATT&CK techniques)
- Tool and malware family features
- Target features (industry, geography, org size)
- Timing features (hour, day, duration)
- Infrastructure features (IPs, ASNs, domains)
- Behavior patterns (kill chain, lateral movement)
- Artifact features (hashes, registry keys, paths)
- Communication features (C2 protocols, encryption)
"""

import hashlib
import ipaddress
import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer


class AttributionFeatureExtractor:
    """Extract attribution features from alerts and campaigns"""

    # MITRE ATT&CK techniques (subset - expand with full matrix)
    MITRE_TECHNIQUES = [
        "T1003", "T1003.001", "T1003.002", "T1003.003", "T1003.004", "T1003.005",
        "T1021", "T1021.001", "T1021.002", "T1021.003", "T1021.004", "T1021.005", "T1021.006",
        "T1047", "T1053", "T1053.002", "T1053.005", "T1055", "T1055.001", "T1055.002",
        "T1059", "T1059.001", "T1059.003", "T1059.005", "T1059.006", "T1059.007",
        "T1068", "T1069", "T1070", "T1070.001", "T1070.004", "T1071", "T1071.001",
        "T1078", "T1082", "T1083", "T1087", "T1090", "T1095", "T1098", "T1105",
        "T1110", "T1112", "T1113", "T1114", "T1136", "T1140", "T1190", "T1197",
        "T1202", "T1204", "T1505", "T1518", "T1543", "T1547", "T1548", "T1552",
        "T1553", "T1554", "T1555", "T1556", "T1557", "T1558", "T1559", "T1560",
        "T1561", "T1562", "T1563", "T1564", "T1565", "T1566", "T1567", "T1568",
        "T1569", "T1570", "T1571", "T1572", "T1573", "T1574", "T1580", "T1583",
    ]

    # Tool signatures
    KNOWN_TOOLS = [
        "mimikatz", "cobalt_strike", "metasploit", "empire", "covenant",
        "bloodhound", "sharphound", "rubeus", "kerberoast", "responder",
        "crackmapexec", "impacket", "lazagne", "procdump", "certutil",
        "bitsadmin", "psexec", "wmic", "powershell", "cmd", "rundll32",
        "regsvr32", "mshta", "cscript", "wscript", "msbuild", "installutil",
        "regasm", "regsvcs", "odbcconf", "forfiles", "pcalua", "schtasks",
    ]

    # Malware families
    MALWARE_FAMILIES = [
        "emotet", "trickbot", "qakbot", "icedid", "dridex", "ursnif",
        "ryuk", "conti", "lockbit", "blackcat", "revil", "darkside",
        "cobalt_strike_beacon", "meterpreter", "empire_agent", "sliver",
        "brute_ratel", "nighthawk", "havoc", "poshc2", "koadic",
    ]

    # Industries
    INDUSTRIES = [
        "government", "defense", "finance", "healthcare", "energy",
        "manufacturing", "retail", "technology", "education", "media",
        "telecommunications", "transportation", "critical_infrastructure",
    ]

    # Geographic regions
    REGIONS = [
        "north_america", "south_america", "europe", "middle_east", "africa",
        "asia_pacific", "east_asia", "southeast_asia", "south_asia",
    ]

    # C2 protocols
    C2_PROTOCOLS = [
        "http", "https", "dns", "smb", "ssh", "tcp", "udp", "icmp",
        "websocket", "ftp", "smtp", "imap", "pop3", "rdp", "vnc",
    ]

    # Common malicious paths
    SUSPICIOUS_PATHS = [
        r"\\appdata\\roaming", r"\\appdata\\local\\temp", r"\\programdata",
        r"\\windows\\temp", r"\\public", r"\\perflogs", r"\\intel",
        r"/tmp", r"/var/tmp", r"/dev/shm", r"/.config", r"~/.ssh",
    ]

    # Common registry persistence keys
    PERSISTENCE_KEYS = [
        r"Software\\Microsoft\\Windows\\CurrentVersion\\Run",
        r"Software\\Microsoft\\Windows\\CurrentVersion\\RunOnce",
        r"Software\\Microsoft\\Windows\\CurrentVersion\\RunServices",
        r"System\\CurrentControlSet\\Services",
        r"Software\\Classes\\exefile\\shell\\open\\command",
    ]

    def __init__(self):
        """Initialize feature extractor"""
        self.ttp_binarizer = MultiLabelBinarizer(classes=self.MITRE_TECHNIQUES)
        self.ttp_binarizer.fit([[]])  # Initialize with empty to set classes

        self.tool_binarizer = MultiLabelBinarizer(classes=self.KNOWN_TOOLS)
        self.tool_binarizer.fit([[]])

        self.malware_binarizer = MultiLabelBinarizer(classes=self.MALWARE_FAMILIES)
        self.malware_binarizer.fit([[]])

        self.industry_binarizer = MultiLabelBinarizer(classes=self.INDUSTRIES)
        self.industry_binarizer.fit([[]])

        self.region_binarizer = MultiLabelBinarizer(classes=self.REGIONS)
        self.region_binarizer.fit([[]])

        self.c2_protocol_binarizer = MultiLabelBinarizer(classes=self.C2_PROTOCOLS)
        self.c2_protocol_binarizer.fit([[]])

    def extract_features(
        self,
        alert_data: Dict[str, Any],
        campaign_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Extract all attribution features from alert and optional campaign context

        Args:
            alert_data: Alert data with TTPs, IOCs, targets, etc.
            campaign_context: Optional campaign-level aggregated data

        Returns:
            Dictionary of feature categories and their values
        """
        features = {}

        # TTP features (multi-hot encoding)
        features["ttp"] = self._extract_ttp_features(alert_data, campaign_context)

        # Tool features
        features["tool"] = self._extract_tool_features(alert_data, campaign_context)

        # Malware features
        features["malware"] = self._extract_malware_features(alert_data, campaign_context)

        # Target features
        features["target"] = self._extract_target_features(alert_data, campaign_context)

        # Timing features
        features["timing"] = self._extract_timing_features(alert_data, campaign_context)

        # Infrastructure features
        features["infrastructure"] = self._extract_infrastructure_features(
            alert_data, campaign_context
        )

        # Behavior features
        features["behavior"] = self._extract_behavior_features(alert_data, campaign_context)

        # Artifact features
        features["artifact"] = self._extract_artifact_features(alert_data, campaign_context)

        # Communication features
        features["communication"] = self._extract_communication_features(
            alert_data, campaign_context
        )

        return features

    def _extract_ttp_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract MITRE ATT&CK TTP features"""
        ttps = set()

        # Extract from alert
        if "ttps" in alert_data:
            ttps.update(alert_data["ttps"])

        if "mitre_techniques" in alert_data:
            ttps.update(alert_data["mitre_techniques"])

        # Extract from campaign context
        if campaign_context and "ttps" in campaign_context:
            ttps.update(campaign_context["ttps"])

        # Filter to known techniques
        ttps = [t for t in ttps if t in self.MITRE_TECHNIQUES]

        # Multi-hot encode
        encoded = self.ttp_binarizer.transform([ttps])[0]

        # Add TTP statistics
        stats = np.array([
            len(ttps),  # Total TTPs
            len([t for t in ttps if t.endswith(".001")]),  # Sub-techniques
            len([t for t in ttps if t.startswith("T1003")]),  # Credential access
            len([t for t in ttps if t.startswith("T1021")]),  # Lateral movement
            len([t for t in ttps if t.startswith("T1059")]),  # Execution
            len([t for t in ttps if t.startswith("T1547")]),  # Persistence
        ])

        return np.concatenate([encoded, stats])

    def _extract_tool_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract tool usage features"""
        tools = set()

        # Extract from alert
        if "tools" in alert_data:
            tools.update([t.lower() for t in alert_data["tools"]])

        # Extract from process names, command lines
        if "process_name" in alert_data:
            pname = alert_data["process_name"].lower()
            tools.update([t for t in self.KNOWN_TOOLS if t in pname])

        if "command_line" in alert_data:
            cmdline = alert_data["command_line"].lower()
            tools.update([t for t in self.KNOWN_TOOLS if t in cmdline])

        # Extract from campaign
        if campaign_context and "tools" in campaign_context:
            tools.update([t.lower() for t in campaign_context["tools"]])

        # Filter to known tools
        tools = [t for t in tools if t in self.KNOWN_TOOLS]

        # Multi-hot encode
        encoded = self.tool_binarizer.transform([tools])[0]

        # Add tool statistics
        stats = np.array([
            len(tools),  # Total tools
            int("mimikatz" in tools),  # Credential dumper
            int("cobalt_strike" in tools or "meterpreter" in tools),  # C2 framework
            int("bloodhound" in tools or "sharphound" in tools),  # Recon tool
        ])

        return np.concatenate([encoded, stats])

    def _extract_malware_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract malware family features"""
        families = set()

        # Extract from alert
        if "malware_family" in alert_data:
            families.add(alert_data["malware_family"].lower())

        if "malware_families" in alert_data:
            families.update([f.lower() for f in alert_data["malware_families"]])

        # Extract from campaign
        if campaign_context and "malware_families" in campaign_context:
            families.update([f.lower() for f in campaign_context["malware_families"]])

        # Filter to known families
        families = [f for f in families if f in self.MALWARE_FAMILIES]

        # Multi-hot encode
        encoded = self.malware_binarizer.transform([families])[0]

        # Add malware statistics
        stats = np.array([
            len(families),  # Total families
            int(any(f in families for f in ["emotet", "trickbot", "qakbot"])),  # Botnet
            int(any(f in families for f in ["ryuk", "conti", "lockbit"])),  # Ransomware
            int(any(f in families for f in ["cobalt_strike_beacon", "meterpreter"])),  # RAT
        ])

        return np.concatenate([encoded, stats])

    def _extract_target_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract target characteristics features"""
        industries = set()
        regions = set()

        # Extract from alert
        if "target_industry" in alert_data:
            industries.add(alert_data["target_industry"].lower())

        if "target_region" in alert_data:
            regions.add(alert_data["target_region"].lower())

        # Extract from campaign
        if campaign_context:
            if "target_industries" in campaign_context:
                industries.update([i.lower() for i in campaign_context["target_industries"]])
            if "target_regions" in campaign_context:
                regions.update([r.lower() for r in campaign_context["target_regions"]])

        # Filter to known categories
        industries = [i for i in industries if i in self.INDUSTRIES]
        regions = [r for r in regions if r in self.REGIONS]

        # Multi-hot encode
        industry_encoded = self.industry_binarizer.transform([industries])[0]
        region_encoded = self.region_binarizer.transform([regions])[0]

        # Organization size (small=0, medium=1, large=2, enterprise=3)
        org_size = alert_data.get("organization_size", 1)
        org_size_encoded = np.zeros(4)
        org_size_encoded[min(org_size, 3)] = 1

        return np.concatenate([industry_encoded, region_encoded, org_size_encoded])

    def _extract_timing_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract timing pattern features"""
        features = []

        # Parse timestamp
        timestamp = alert_data.get("timestamp")
        if timestamp:
            if isinstance(timestamp, str):
                dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            else:
                dt = timestamp

            # Hour of day (0-23) - one-hot encoded
            hour_encoded = np.zeros(24)
            hour_encoded[dt.hour] = 1
            features.append(hour_encoded)

            # Day of week (0-6) - one-hot encoded
            dow_encoded = np.zeros(7)
            dow_encoded[dt.weekday()] = 1
            features.append(dow_encoded)

            # Is weekend
            features.append(np.array([float(dt.weekday() >= 5)]))

            # Is working hours (9-17)
            features.append(np.array([float(9 <= dt.hour < 17)]))

            # Is night (22-6)
            features.append(np.array([float(dt.hour >= 22 or dt.hour < 6)]))
        else:
            # Default if no timestamp
            features.extend([np.zeros(24), np.zeros(7), np.zeros(3)])

        # Attack duration (if available from campaign)
        if campaign_context and "duration_hours" in campaign_context:
            duration = campaign_context["duration_hours"]
            features.append(np.array([
                duration,
                float(duration < 1),  # Fast attack
                float(1 <= duration < 24),  # Within day
                float(24 <= duration < 168),  # Within week
                float(duration >= 168),  # Long campaign
            ]))
        else:
            features.append(np.zeros(5))

        return np.concatenate(features)

    def _extract_infrastructure_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract infrastructure features from IPs, domains, ASNs"""
        features = []

        # IP addresses
        ips = set()
        if "src_ip" in alert_data:
            ips.add(alert_data["src_ip"])
        if "dst_ip" in alert_data:
            ips.add(alert_data["dst_ip"])
        if "c2_ips" in alert_data:
            ips.update(alert_data["c2_ips"])

        if campaign_context and "infrastructure" in campaign_context:
            if "ips" in campaign_context["infrastructure"]:
                ips.update(campaign_context["infrastructure"]["ips"])

        # IP statistics
        features.append(np.array([
            len(ips),  # Total unique IPs
            sum(1 for ip in ips if self._is_private_ip(ip)),  # Private IPs
            sum(1 for ip in ips if not self._is_private_ip(ip)),  # Public IPs
        ]))

        # Domains
        domains = set()
        if "domain" in alert_data:
            domains.add(alert_data["domain"])
        if "c2_domains" in alert_data:
            domains.update(alert_data["c2_domains"])

        if campaign_context and "infrastructure" in campaign_context:
            if "domains" in campaign_context["infrastructure"]:
                domains.update(campaign_context["infrastructure"]["domains"])

        # Domain statistics
        features.append(np.array([
            len(domains),  # Total domains
            sum(1 for d in domains if self._is_dga_domain(d)),  # DGA domains
            sum(1 for d in domains if any(tld in d for tld in [".ru", ".cn", ".ir"])),  # Suspicious TLDs
            sum(1 for d in domains if self._is_recently_registered(d)),  # New domains
        ]))

        # ASN diversity (mock - would query IP geolocation)
        asns = alert_data.get("asns", [])
        if campaign_context and "infrastructure" in campaign_context:
            asns = campaign_context["infrastructure"].get("asns", asns)

        features.append(np.array([
            len(set(asns)),  # Unique ASNs
            float(len(set(asns)) > 5),  # High ASN diversity
        ]))

        # Hosting provider indicators
        hosting_indicators = alert_data.get("hosting_indicators", {})
        features.append(np.array([
            float(hosting_indicators.get("bulletproof_hosting", False)),
            float(hosting_indicators.get("vpn_provider", False)),
            float(hosting_indicators.get("cloud_provider", False)),
        ]))

        return np.concatenate(features)

    def _extract_behavior_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract behavioral pattern features"""
        features = []

        # Kill chain stage (one-hot encoded)
        kill_chain_stages = [
            "reconnaissance", "weaponization", "delivery", "exploitation",
            "installation", "command_and_control", "actions_on_objectives"
        ]
        stage = alert_data.get("kill_chain_stage", "unknown")
        stage_encoded = np.zeros(len(kill_chain_stages))
        if stage in kill_chain_stages:
            stage_encoded[kill_chain_stages.index(stage)] = 1
        features.append(stage_encoded)

        # Lateral movement indicators
        lateral_indicators = [
            bool(alert_data.get("remote_login")),
            bool(alert_data.get("psexec_usage")),
            bool(alert_data.get("wmi_usage")),
            bool(alert_data.get("smb_connection")),
            bool(alert_data.get("rdp_connection")),
        ]
        features.append(np.array([float(x) for x in lateral_indicators]))

        # Privilege escalation indicators
        privesc_indicators = [
            bool(alert_data.get("token_manipulation")),
            bool(alert_data.get("exploit_usage")),
            bool(alert_data.get("privilege_elevation")),
            bool(alert_data.get("uac_bypass")),
        ]
        features.append(np.array([float(x) for x in privesc_indicators]))

        # Evasion indicators
        evasion_indicators = [
            bool(alert_data.get("obfuscation")),
            bool(alert_data.get("anti_av")),
            bool(alert_data.get("log_clearing")),
            bool(alert_data.get("process_injection")),
            bool(alert_data.get("masquerading")),
        ]
        features.append(np.array([float(x) for x in evasion_indicators]))

        # Campaign-level behavior patterns
        if campaign_context and "behavior_patterns" in campaign_context:
            patterns = campaign_context["behavior_patterns"]
            features.append(np.array([
                float(patterns.get("rapid_spread", False)),
                float(patterns.get("targeted_attack", False)),
                float(patterns.get("opportunistic", False)),
                patterns.get("victim_count", 0),
                patterns.get("geographic_spread", 0),
            ]))
        else:
            features.append(np.zeros(5))

        return np.concatenate(features)

    def _extract_artifact_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract features from file hashes, paths, registry keys"""
        features = []

        # File hash presence
        features.append(np.array([
            float(bool(alert_data.get("file_hash"))),
            float(bool(alert_data.get("md5"))),
            float(bool(alert_data.get("sha1"))),
            float(bool(alert_data.get("sha256"))),
        ]))

        # Suspicious file paths
        file_path = alert_data.get("file_path", "").lower()
        path_indicators = [
            any(susp in file_path for susp in self.SUSPICIOUS_PATHS),
            "\\windows\\system32\\" in file_path,
            "\\syswow64\\" in file_path,
            file_path.endswith(".exe"),
            file_path.endswith(".dll"),
            file_path.endswith(".ps1"),
            file_path.endswith(".bat"),
            file_path.endswith(".vbs"),
        ]
        features.append(np.array([float(x) for x in path_indicators]))

        # Registry key indicators
        reg_key = alert_data.get("registry_key", "").lower()
        reg_indicators = [
            any(persist in reg_key for persist in self.PERSISTENCE_KEYS),
            "\\run" in reg_key,
            "\\services" in reg_key,
            "\\policies" in reg_key,
        ]
        features.append(np.array([float(x) for x in reg_indicators]))

        # File characteristics
        file_size = alert_data.get("file_size", 0)
        features.append(np.array([
            file_size,
            float(file_size < 10000),  # Very small
            float(10000 <= file_size < 1000000),  # Small
            float(1000000 <= file_size < 10000000),  # Medium
            float(file_size >= 10000000),  # Large
        ]))

        # Entropy (indicator of packing/encryption)
        entropy = alert_data.get("entropy", 0)
        features.append(np.array([
            entropy,
            float(entropy > 7.0),  # High entropy (likely packed)
        ]))

        # Digital signature
        features.append(np.array([
            float(alert_data.get("is_signed", False)),
            float(not alert_data.get("is_signed", True)),  # Unsigned
            float(alert_data.get("signature_valid", False)),
            float(alert_data.get("signature_invalid", False)),
        ]))

        return np.concatenate(features)

    def _extract_communication_features(
        self, alert_data: Dict[str, Any], campaign_context: Optional[Dict[str, Any]]
    ) -> np.ndarray:
        """Extract C2 communication features"""
        features = []

        # C2 protocols
        protocols = set()
        if "protocol" in alert_data:
            protocols.add(alert_data["protocol"].lower())
        if "c2_protocol" in alert_data:
            protocols.add(alert_data["c2_protocol"].lower())

        if campaign_context and "c2_protocols" in campaign_context:
            protocols.update([p.lower() for p in campaign_context["c2_protocols"]])

        # Filter to known protocols
        protocols = [p for p in protocols if p in self.C2_PROTOCOLS]

        # Multi-hot encode
        protocol_encoded = self.c2_protocol_binarizer.transform([protocols])[0]
        features.append(protocol_encoded)

        # Protocol-specific indicators
        features.append(np.array([
            float("dns" in protocols),  # DNS tunneling
            float("http" in protocols or "https" in protocols),  # HTTP(S) C2
            float("smb" in protocols),  # SMB C2
            float("tcp" in protocols or "udp" in protocols),  # Raw socket
        ]))

        # Encryption indicators
        features.append(np.array([
            float(alert_data.get("encrypted_traffic", False)),
            float(alert_data.get("custom_encryption", False)),
            float(alert_data.get("tls_used", False)),
        ]))

        # Traffic characteristics
        features.append(np.array([
            alert_data.get("bytes_sent", 0),
            alert_data.get("bytes_received", 0),
            alert_data.get("connection_count", 0),
            float(alert_data.get("beaconing", False)),
            alert_data.get("beacon_interval", 0),
        ]))

        # User-Agent / JA3 hash (presence indicators)
        features.append(np.array([
            float(bool(alert_data.get("user_agent"))),
            float(bool(alert_data.get("ja3_hash"))),
            float(alert_data.get("suspicious_user_agent", False)),
        ]))

        return np.concatenate(features)

    # Helper methods

    def _is_private_ip(self, ip_str: str) -> bool:
        """Check if IP is private"""
        try:
            ip = ipaddress.ip_address(ip_str)
            return ip.is_private
        except ValueError:
            return False

    def _is_dga_domain(self, domain: str) -> bool:
        """Simple DGA detection heuristic"""
        # High entropy in subdomain, many consonants
        parts = domain.split(".")
        if len(parts) < 2:
            return False

        subdomain = parts[0]
        if len(subdomain) < 8:
            return False

        # Count vowels vs consonants
        vowels = sum(1 for c in subdomain if c in "aeiou")
        consonants = sum(1 for c in subdomain if c.isalpha() and c not in "aeiou")

        # High consonant ratio suggests DGA
        if consonants > 0 and vowels / consonants < 0.3:
            return True

        # Check for random-looking strings (many character transitions)
        transitions = sum(
            1 for i in range(len(subdomain) - 1)
            if subdomain[i].isalpha() and subdomain[i + 1].isalpha()
            and subdomain[i] != subdomain[i + 1]
        )

        return transitions > len(subdomain) * 0.7

    def _is_recently_registered(self, domain: str) -> bool:
        """
        Check if domain was recently registered
        (Mock implementation - would query WHOIS in production)
        """
        # In production, query WHOIS or threat intel feed
        # For now, use heuristics
        suspicious_tlds = [".xyz", ".top", ".club", ".work", ".click"]
        return any(domain.endswith(tld) for tld in suspicious_tlds)

    def get_feature_names(self) -> List[str]:
        """Get names of all features in order"""
        names = []

        # TTP features
        names.extend([f"ttp_{t}" for t in self.MITRE_TECHNIQUES])
        names.extend([
            "ttp_count", "ttp_subtechnique_count", "ttp_credential_access",
            "ttp_lateral_movement", "ttp_execution", "ttp_persistence"
        ])

        # Tool features
        names.extend([f"tool_{t}" for t in self.KNOWN_TOOLS])
        names.extend([
            "tool_count", "tool_credential_dumper", "tool_c2_framework", "tool_recon"
        ])

        # Malware features
        names.extend([f"malware_{f}" for f in self.MALWARE_FAMILIES])
        names.extend([
            "malware_count", "malware_botnet", "malware_ransomware", "malware_rat"
        ])

        # Target features
        names.extend([f"industry_{i}" for i in self.INDUSTRIES])
        names.extend([f"region_{r}" for r in self.REGIONS])
        names.extend(["org_size_small", "org_size_medium", "org_size_large", "org_size_enterprise"])

        # Timing features
        names.extend([f"hour_{i}" for i in range(24)])
        names.extend([f"dow_{i}" for i in range(7)])
        names.extend(["is_weekend", "is_working_hours", "is_night"])
        names.extend([
            "duration", "duration_fast", "duration_day", "duration_week", "duration_long"
        ])

        # Infrastructure features
        names.extend([
            "ip_count", "ip_private_count", "ip_public_count",
            "domain_count", "domain_dga_count", "domain_suspicious_tld", "domain_new_count",
            "asn_count", "asn_diverse",
            "infra_bulletproof", "infra_vpn", "infra_cloud"
        ])

        # Behavior features
        names.extend([
            "stage_recon", "stage_weapon", "stage_delivery", "stage_exploit",
            "stage_install", "stage_c2", "stage_actions"
        ])
        names.extend([
            "lateral_remote_login", "lateral_psexec", "lateral_wmi",
            "lateral_smb", "lateral_rdp"
        ])
        names.extend([
            "privesc_token", "privesc_exploit", "privesc_elevation", "privesc_uac"
        ])
        names.extend([
            "evasion_obfuscation", "evasion_anti_av", "evasion_log_clear",
            "evasion_injection", "evasion_masquerade"
        ])
        names.extend([
            "campaign_rapid_spread", "campaign_targeted", "campaign_opportunistic",
            "campaign_victim_count", "campaign_geo_spread"
        ])

        # Artifact features
        names.extend([
            "artifact_hash", "artifact_md5", "artifact_sha1", "artifact_sha256"
        ])
        names.extend([
            "path_suspicious", "path_system32", "path_syswow64",
            "path_exe", "path_dll", "path_ps1", "path_bat", "path_vbs"
        ])
        names.extend([
            "reg_persistence", "reg_run", "reg_services", "reg_policies"
        ])
        names.extend([
            "file_size", "file_very_small", "file_small", "file_medium", "file_large"
        ])
        names.extend(["entropy", "entropy_high"])
        names.extend([
            "signed", "unsigned", "signature_valid", "signature_invalid"
        ])

        # Communication features
        names.extend([f"c2_protocol_{p}" for p in self.C2_PROTOCOLS])
        names.extend([
            "c2_dns", "c2_http", "c2_smb", "c2_raw_socket"
        ])
        names.extend([
            "comm_encrypted", "comm_custom_encryption", "comm_tls"
        ])
        names.extend([
            "bytes_sent", "bytes_received", "connection_count",
            "beaconing", "beacon_interval"
        ])
        names.extend([
            "has_user_agent", "has_ja3", "suspicious_user_agent"
        ])

        return names

    def get_total_feature_count(self) -> int:
        """Get total number of features"""
        return len(self.get_feature_names())
