"""
STIX 2.1 Parser for Tamandua EDR.

Parses STIX 2.1 bundles and extracts structured threat intelligence including:
- Indicators (IOCs)
- Malware families
- Threat actors
- Campaigns
- Attack patterns (MITRE ATT&CK)
- Relationships
- Sightings

Supports STIX pattern parsing to extract indicator values.
"""

import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import structlog

logger = structlog.get_logger(__name__)


class StixObject:
    """Represents a STIX 2.1 Domain Object (SDO) or Cyber Observable Object (SCO)."""

    def __init__(self, data: Dict[str, Any]):
        self.data = data
        self.object_type = data.get("type")
        self.id = data.get("id")
        self.spec_version = data.get("spec_version", "2.1")
        self.created = data.get("created")
        self.modified = data.get("modified")

    def __repr__(self) -> str:
        return f"<StixObject type={self.object_type} id={self.id}>"

    @property
    def is_indicator(self) -> bool:
        return self.object_type == "indicator"

    @property
    def is_malware(self) -> bool:
        return self.object_type == "malware"

    @property
    def is_threat_actor(self) -> bool:
        return self.object_type == "threat-actor"

    @property
    def is_campaign(self) -> bool:
        return self.object_type == "campaign"

    @property
    def is_attack_pattern(self) -> bool:
        return self.object_type == "attack-pattern"

    @property
    def is_relationship(self) -> bool:
        return self.object_type == "relationship"

    @property
    def is_sighting(self) -> bool:
        return self.object_type == "sighting"

    def get_mitre_id(self) -> Optional[str]:
        """Extract MITRE ATT&CK ID from attack-pattern external references."""
        if not self.is_attack_pattern:
            return None

        external_refs = self.data.get("external_references", [])
        for ref in external_refs:
            if ref.get("source_name") == "mitre-attack":
                return ref.get("external_id")
        return None


class StixBundle:
    """Represents a STIX 2.1 Bundle containing multiple STIX objects."""

    def __init__(self, data: Dict[str, Any]):
        if data.get("type") != "bundle":
            raise ValueError("Not a valid STIX bundle")

        self.data = data
        self.id = data.get("id")
        self.objects: List[StixObject] = [
            StixObject(obj) for obj in data.get("objects", [])
        ]

        # Build indexes
        self._build_indexes()

    def _build_indexes(self) -> None:
        """Build internal indexes for fast lookups."""
        self.objects_by_id: Dict[str, StixObject] = {
            obj.id: obj for obj in self.objects if obj.id
        }
        self.objects_by_type: Dict[str, List[StixObject]] = {}

        for obj in self.objects:
            if obj.object_type:
                if obj.object_type not in self.objects_by_type:
                    self.objects_by_type[obj.object_type] = []
                self.objects_by_type[obj.object_type].append(obj)

    def get_by_id(self, object_id: str) -> Optional[StixObject]:
        """Get object by STIX ID."""
        return self.objects_by_id.get(object_id)

    def get_by_type(self, object_type: str) -> List[StixObject]:
        """Get all objects of a specific type."""
        return self.objects_by_type.get(object_type, [])

    @property
    def indicators(self) -> List[StixObject]:
        """Get all indicator objects."""
        return self.get_by_type("indicator")

    @property
    def malware(self) -> List[StixObject]:
        """Get all malware objects."""
        return self.get_by_type("malware")

    @property
    def threat_actors(self) -> List[StixObject]:
        """Get all threat-actor objects."""
        return self.get_by_type("threat-actor")

    @property
    def campaigns(self) -> List[StixObject]:
        """Get all campaign objects."""
        return self.get_by_type("campaign")

    @property
    def attack_patterns(self) -> List[StixObject]:
        """Get all attack-pattern objects."""
        return self.get_by_type("attack-pattern")

    @property
    def relationships(self) -> List[StixObject]:
        """Get all relationship objects."""
        return self.get_by_type("relationship")

    @property
    def sightings(self) -> List[StixObject]:
        """Get all sighting objects."""
        return self.get_by_type("sighting")

    def get_relationships_for(
        self, object_id: str, relationship_type: Optional[str] = None
    ) -> List[StixObject]:
        """Get all relationships involving a specific object."""
        rels = []
        for rel in self.relationships:
            source = rel.data.get("source_ref")
            target = rel.data.get("target_ref")
            rel_type = rel.data.get("relationship_type")

            if source == object_id or target == object_id:
                if relationship_type is None or rel_type == relationship_type:
                    rels.append(rel)
        return rels

    def get_related_objects(
        self, object_id: str, relationship_type: Optional[str] = None
    ) -> List[StixObject]:
        """Get all objects related to a specific object via relationships."""
        relationships = self.get_relationships_for(object_id, relationship_type)
        related_ids: Set[str] = set()

        for rel in relationships:
            source = rel.data.get("source_ref")
            target = rel.data.get("target_ref")

            if source == object_id:
                related_ids.add(target)
            elif target == object_id:
                related_ids.add(source)

        return [self.get_by_id(rid) for rid in related_ids if self.get_by_id(rid)]

    def __repr__(self) -> str:
        return f"<StixBundle id={self.id} objects={len(self.objects)}>"


class StixParser:
    """
    STIX 2.1 Parser with pattern parsing and IOC extraction.

    Supports parsing STIX bundles and converting indicators to internal IOC format.
    """

    # STIX pattern regex patterns
    IPV4_PATTERN = re.compile(r"\[ipv4-addr:value\s*=\s*'([^']+)'\]")
    IPV6_PATTERN = re.compile(r"\[ipv6-addr:value\s*=\s*'([^']+)'\]")
    DOMAIN_PATTERN = re.compile(r"\[domain-name:value\s*=\s*'([^']+)'\]")
    URL_PATTERN = re.compile(r"\[url:value\s*=\s*'([^']+)'\]")
    EMAIL_PATTERN = re.compile(r"\[email-addr:value\s*=\s*'([^']+)'\]")
    FILE_NAME_PATTERN = re.compile(r"\[file:name\s*=\s*'([^']+)'\]")
    FILE_SHA256_PATTERN = re.compile(
        r"\[file:hashes\.\s*['\"]?SHA-256['\"]?\s*=\s*'([^']+)'\]", re.IGNORECASE
    )
    FILE_SHA1_PATTERN = re.compile(
        r"\[file:hashes\.\s*['\"]?SHA-1['\"]?\s*=\s*'([^']+)'\]", re.IGNORECASE
    )
    FILE_MD5_PATTERN = re.compile(
        r"\[file:hashes\.\s*['\"]?MD5['\"]?\s*=\s*'([^']+)'\]", re.IGNORECASE
    )

    @classmethod
    def parse_bundle(cls, bundle_data: Dict[str, Any]) -> StixBundle:
        """Parse a STIX 2.1 bundle from JSON data."""
        try:
            return StixBundle(bundle_data)
        except Exception as e:
            logger.error("stix_bundle_parse_error", error=str(e))
            raise ValueError(f"Failed to parse STIX bundle: {e}")

    @classmethod
    def parse_pattern(cls, pattern: str) -> Optional[Tuple[str, str]]:
        """
        Parse a STIX pattern and extract IOC type and value.

        Returns:
            Tuple of (ioc_type, ioc_value) or None if pattern cannot be parsed.

        Supported patterns:
        - [ipv4-addr:value = '1.2.3.4']
        - [ipv6-addr:value = '2001:db8::1']
        - [domain-name:value = 'evil.com']
        - [url:value = 'http://evil.com/malware']
        - [email-addr:value = 'badguy@evil.com']
        - [file:name = 'malware.exe']
        - [file:hashes.'SHA-256' = 'abc123...']
        - [file:hashes.'SHA-1' = 'def456...']
        - [file:hashes.MD5 = 'ghi789...']
        """
        if not pattern or not isinstance(pattern, str):
            return None

        pattern = pattern.strip()

        # Try IPv4
        match = cls.IPV4_PATTERN.search(pattern)
        if match:
            return ("ip", match.group(1))

        # Try IPv6
        match = cls.IPV6_PATTERN.search(pattern)
        if match:
            return ("ip", match.group(1))

        # Try domain
        match = cls.DOMAIN_PATTERN.search(pattern)
        if match:
            return ("domain", match.group(1))

        # Try URL
        match = cls.URL_PATTERN.search(pattern)
        if match:
            return ("url", match.group(1))

        # Try email
        match = cls.EMAIL_PATTERN.search(pattern)
        if match:
            return ("email", match.group(1))

        # Try file name
        match = cls.FILE_NAME_PATTERN.search(pattern)
        if match:
            return ("filename", match.group(1))

        # Try SHA-256
        match = cls.FILE_SHA256_PATTERN.search(pattern)
        if match:
            return ("hash_sha256", match.group(1))

        # Try SHA-1
        match = cls.FILE_SHA1_PATTERN.search(pattern)
        if match:
            return ("hash_sha1", match.group(1))

        # Try MD5
        match = cls.FILE_MD5_PATTERN.search(pattern)
        if match:
            return ("hash_md5", match.group(1))

        logger.debug("unsupported_stix_pattern", pattern=pattern)
        return None

    @classmethod
    def indicator_to_ioc(cls, indicator: StixObject) -> Optional[Dict[str, Any]]:
        """
        Convert a STIX indicator to internal IOC format.

        Returns:
            IOC dict with keys: type, value, source, confidence, description, tags
        """
        if not indicator.is_indicator:
            return None

        pattern = indicator.data.get("pattern")
        if not pattern:
            logger.warning("indicator_missing_pattern", indicator_id=indicator.id)
            return None

        parsed = cls.parse_pattern(pattern)
        if not parsed:
            logger.warning("pattern_parse_failed", pattern=pattern)
            return None

        ioc_type, ioc_value = parsed

        # Extract metadata
        name = indicator.data.get("name", "")
        description = indicator.data.get("description", name)
        labels = indicator.data.get("labels", [])
        confidence = indicator.data.get("confidence", 50)
        created_by = indicator.data.get("created_by_ref", "")

        # Normalize confidence (STIX uses 0-100, internal uses 0.0-1.0)
        if isinstance(confidence, int) and 0 <= confidence <= 100:
            confidence_float = confidence / 100.0
        elif isinstance(confidence, float) and 0.0 <= confidence <= 1.0:
            confidence_float = confidence
        else:
            confidence_float = 0.5

        # Determine severity from confidence
        if confidence_float >= 0.9:
            severity = "critical"
        elif confidence_float >= 0.7:
            severity = "high"
        elif confidence_float >= 0.4:
            severity = "medium"
        else:
            severity = "low"

        # Build source identifier
        source = "stix_import"
        if created_by:
            source = f"stix_{created_by[:20]}"

        return {
            "type": ioc_type,
            "value": ioc_value.lower(),
            "source": source,
            "severity": severity,
            "confidence": confidence_float,
            "description": description or f"{ioc_type}: {ioc_value}",
            "tags": list(set(labels + ["stix_import"])),
            "enabled": True,
            "stix_id": indicator.id,
            "created": indicator.created,
            "modified": indicator.modified,
        }

    @classmethod
    def extract_iocs_from_bundle(
        cls, bundle: StixBundle
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Extract IOCs from a STIX bundle with context enrichment.

        Returns:
            Tuple of (iocs, context) where context contains threat actors,
            malware families, campaigns, and MITRE techniques.
        """
        iocs = []
        context = {
            "threat_actors": [],
            "malware_families": [],
            "campaigns": [],
            "mitre_techniques": [],
            "relationships": [],
        }

        # Extract IOCs from indicators
        for indicator in bundle.indicators:
            ioc = cls.indicator_to_ioc(indicator)
            if ioc:
                # Enrich with related objects
                related = bundle.get_related_objects(indicator.id)

                for rel_obj in related:
                    if rel_obj.is_malware:
                        malware_name = rel_obj.data.get("name")
                        if malware_name:
                            ioc.setdefault("tags", []).append(f"malware:{malware_name}")
                            if malware_name not in context["malware_families"]:
                                context["malware_families"].append(malware_name)

                    elif rel_obj.is_threat_actor:
                        actor_name = rel_obj.data.get("name")
                        if actor_name:
                            ioc.setdefault("tags", []).append(f"actor:{actor_name}")
                            if actor_name not in context["threat_actors"]:
                                context["threat_actors"].append(actor_name)

                    elif rel_obj.is_campaign:
                        campaign_name = rel_obj.data.get("name")
                        if campaign_name:
                            ioc.setdefault("tags", []).append(f"campaign:{campaign_name}")
                            if campaign_name not in context["campaigns"]:
                                context["campaigns"].append(campaign_name)

                    elif rel_obj.is_attack_pattern:
                        mitre_id = rel_obj.get_mitre_id()
                        if mitre_id:
                            ioc.setdefault("tags", []).append(f"mitre:{mitre_id}")
                            if mitre_id not in context["mitre_techniques"]:
                                context["mitre_techniques"].append(mitre_id)

                iocs.append(ioc)

        # Extract context objects
        for threat_actor in bundle.threat_actors:
            name = threat_actor.data.get("name")
            if name and name not in context["threat_actors"]:
                context["threat_actors"].append(name)

        for malware in bundle.malware:
            name = malware.data.get("name")
            if name and name not in context["malware_families"]:
                context["malware_families"].append(name)

        for campaign in bundle.campaigns:
            name = campaign.data.get("name")
            if name and name not in context["campaigns"]:
                context["campaigns"].append(name)

        for attack_pattern in bundle.attack_patterns:
            mitre_id = attack_pattern.get_mitre_id()
            if mitre_id and mitre_id not in context["mitre_techniques"]:
                context["mitre_techniques"].append(mitre_id)

        # Extract relationships
        for rel in bundle.relationships:
            context["relationships"].append(
                {
                    "source": rel.data.get("source_ref"),
                    "target": rel.data.get("target_ref"),
                    "type": rel.data.get("relationship_type"),
                }
            )

        logger.info(
            "stix_bundle_extracted",
            iocs=len(iocs),
            threat_actors=len(context["threat_actors"]),
            malware_families=len(context["malware_families"]),
            campaigns=len(context["campaigns"]),
            mitre_techniques=len(context["mitre_techniques"]),
        )

        return iocs, context

    @classmethod
    def create_indicator_from_ioc(cls, ioc: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert an internal IOC to a STIX 2.1 indicator.

        Args:
            ioc: IOC dict with keys: type, value, description, tags, confidence

        Returns:
            STIX indicator object as dict
        """
        ioc_type = ioc.get("type")
        ioc_value = ioc.get("value")

        if not ioc_type or not ioc_value:
            raise ValueError("IOC must have type and value")

        # Generate STIX pattern
        pattern = cls.generate_pattern(ioc_type, ioc_value)

        # Generate STIX ID
        stix_id = ioc.get("stix_id") or f"indicator--{uuid.uuid4()}"

        # Normalize confidence
        confidence = ioc.get("confidence", 0.5)
        if isinstance(confidence, float) and 0.0 <= confidence <= 1.0:
            stix_confidence = int(confidence * 100)
        else:
            stix_confidence = 50

        now = datetime.utcnow().isoformat() + "Z"
        created = ioc.get("created") or now
        modified = ioc.get("modified") or now

        return {
            "type": "indicator",
            "spec_version": "2.1",
            "id": stix_id,
            "created": created,
            "modified": modified,
            "name": ioc.get("description", f"{ioc_type}: {ioc_value}"),
            "description": f"IOC from Tamandua EDR: {ioc_type} indicator",
            "pattern": pattern,
            "pattern_type": "stix",
            "valid_from": created,
            "labels": ioc.get("tags", []),
            "confidence": stix_confidence,
            "indicator_types": cls.determine_indicator_types(ioc),
        }

    @classmethod
    def generate_pattern(cls, ioc_type: str, ioc_value: str) -> str:
        """Generate a STIX pattern from IOC type and value."""
        escaped = ioc_value.replace("\\", "\\\\").replace("'", "\\'")

        patterns = {
            "ip": f"[ipv4-addr:value = '{escaped}']",
            "domain": f"[domain-name:value = '{escaped}']",
            "url": f"[url:value = '{escaped}']",
            "email": f"[email-addr:value = '{escaped}']",
            "filename": f"[file:name = '{escaped}']",
            "hash_sha256": f"[file:hashes.'SHA-256' = '{escaped}']",
            "hash_sha1": f"[file:hashes.'SHA-1' = '{escaped}']",
            "hash_md5": f"[file:hashes.MD5 = '{escaped}']",
        }

        return patterns.get(ioc_type, f"[artifact:payload_bin = '{escaped}']")

    @classmethod
    def determine_indicator_types(cls, ioc: Dict[str, Any]) -> List[str]:
        """Determine STIX indicator types from IOC metadata."""
        base_types = ["malicious-activity"]
        tags = ioc.get("tags", [])

        for tag in tags:
            tag_lower = tag.lower()
            if "c2" in tag_lower or "command" in tag_lower:
                base_types.append("command-and-control")
            elif "phish" in tag_lower:
                base_types.append("phishing")
            elif "ransomware" in tag_lower:
                base_types.append("ransomware")

        return list(set(base_types))

    @classmethod
    def create_bundle(cls, objects: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create a STIX 2.1 bundle from a list of STIX objects."""
        return {
            "type": "bundle",
            "id": f"bundle--{uuid.uuid4()}",
            "objects": objects,
        }
