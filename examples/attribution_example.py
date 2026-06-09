#!/usr/bin/env python3
"""
Attribution System Example

Demonstrates how to use the threat actor attribution system.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.attribution import (
    AttributionFeatureExtractor,
    TTPEmbedder,
    AttributionClassifier,
    AttributionExplainer,
)


def example_1_basic_attribution():
    """Example 1: Basic alert attribution"""
    print("=" * 60)
    print("Example 1: Basic Alert Attribution")
    print("=" * 60)

    # Sample alert data
    alert_data = {
        "ttps": ["T1003.001", "T1047", "T1059.001"],
        "mitre_techniques": ["T1003.001", "T1047", "T1059.001"],
        "tools": ["mimikatz", "powershell"],
        "process_name": "powershell.exe",
        "command_line": "powershell.exe -enc ABC123...",
        "target_industry": "government",
        "target_region": "north_america",
        "organization_size": 2,
        "timestamp": "2024-01-15T10:30:00Z",
        "src_ip": "10.0.1.50",
        "dst_ip": "192.168.1.100",
        "domain": "malicious-c2.com",
        "file_path": "C:\\Windows\\Temp\\malware.exe",
        "file_hash": "abc123def456...",
        "file_size": 524288,
        "entropy": 7.8,
        "is_signed": False,
        "protocol": "https",
        "beaconing": True,
        "metadata": {
            "remote_login": True,
            "lateral_movement": True,
        },
    }

    # Initialize components
    print("\nInitializing attribution system...")
    extractor = AttributionFeatureExtractor()
    classifier = AttributionClassifier(
        feature_dim=extractor.get_total_feature_count()
    )

    # Note: In production, load trained model
    # classifier.load("models/attribution")

    # Extract features
    print("Extracting features...")
    features = extractor.extract_features(alert_data)
    print(f"✓ Extracted {sum(len(f) for f in features.values())} features")

    # Make prediction (requires trained model)
    print("\n⚠ Skipping prediction (model not trained)")
    print("Train model with: python scripts/train_attribution_model.py --synthetic")

    print("\n" + "=" * 60)


def example_2_ttp_embeddings():
    """Example 2: TTP semantic embeddings"""
    print("=" * 60)
    print("Example 2: TTP Semantic Embeddings")
    print("=" * 60)

    embedder = TTPEmbedder()

    # Embed single technique
    print("\nEmbedding T1003.001 (LSASS Memory)...")
    embedding = embedder.embed_technique("T1003.001")
    print(f"✓ Embedding shape: {embedding.shape}")
    print(f"✓ First 5 dimensions: {embedding[:5]}")

    # Find similar techniques
    print("\nFinding similar techniques...")
    similar = embedder.find_similar_techniques("T1003.001", top_k=5)
    print("✓ Most similar to T1003.001:")
    for technique, similarity in similar:
        print(f"  - {technique}: {similarity:.3f}")

    # Aggregate multiple TTPs
    print("\nAggregating campaign TTPs...")
    ttps = ["T1003.001", "T1047", "T1059.001"]
    campaign_embedding = embedder.aggregate_embeddings(ttps, method="weighted_mean")
    print(f"✓ Campaign embedding shape: {campaign_embedding.shape}")

    print("\n" + "=" * 60)


def example_3_feature_extraction():
    """Example 3: Feature extraction details"""
    print("=" * 60)
    print("Example 3: Feature Extraction Details")
    print("=" * 60)

    extractor = AttributionFeatureExtractor()

    # Show feature categories
    print("\nFeature categories:")
    feature_names = extractor.get_feature_names()

    categories = {
        "TTP": len([n for n in feature_names if n.startswith("ttp_")]),
        "Tool": len([n for n in feature_names if n.startswith("tool_")]),
        "Malware": len([n for n in feature_names if n.startswith("malware_")]),
        "Target": len([n for n in feature_names if "industry_" in n or "region_" in n]),
        "Timing": len([n for n in feature_names if "hour_" in n or "dow_" in n]),
        "Infrastructure": len([n for n in feature_names if "ip_" in n or "domain_" in n]),
        "Other": len(feature_names),
    }

    for cat, count in categories.items():
        print(f"  {cat}: {count} features")

    print(f"\nTotal features: {extractor.get_total_feature_count()}")

    # Show sample features
    print("\nSample TTP features:")
    ttp_features = [n for n in feature_names if n.startswith("ttp_T")][:5]
    for feature in ttp_features:
        print(f"  - {feature}")

    print("\n" + "=" * 60)


def example_4_campaign_detection():
    """Example 4: Campaign-level features"""
    print("=" * 60)
    print("Example 4: Campaign-Level Features")
    print("=" * 60)

    extractor = AttributionFeatureExtractor()

    # Simulate multiple alerts in a campaign
    alerts = [
        {
            "ttps": ["T1003.001", "T1047"],
            "tools": ["mimikatz"],
            "target_industry": "government",
            "target_region": "north_america",
            "timestamp": "2024-01-15T10:00:00Z",
            "src_ip": "10.0.1.50",
        },
        {
            "ttps": ["T1059.001", "T1047"],
            "tools": ["powershell"],
            "target_industry": "government",
            "target_region": "north_america",
            "timestamp": "2024-01-15T11:30:00Z",
            "src_ip": "10.0.1.51",
        },
        {
            "ttps": ["T1003.001", "T1021.002"],
            "tools": ["mimikatz"],
            "target_industry": "government",
            "target_region": "north_america",
            "timestamp": "2024-01-15T13:00:00Z",
            "src_ip": "10.0.1.52",
        },
    ]

    print(f"\nAnalyzing campaign with {len(alerts)} alerts...")

    # Aggregate campaign features
    campaign_context = {
        "ttps": list(set(sum([a.get("ttps", []) for a in alerts], []))),
        "tools": list(set(sum([a.get("tools", []) for a in alerts], []))),
        "target_industries": list(set([a.get("target_industry") for a in alerts if a.get("target_industry")])),
        "target_regions": list(set([a.get("target_region") for a in alerts if a.get("target_region")])),
        "infrastructure": {
            "ips": list(set([a.get("src_ip") for a in alerts if a.get("src_ip")])),
        },
        "behavior_patterns": {
            "victim_count": len(set([a.get("src_ip") for a in alerts])),
        },
    }

    print(f"✓ Unique TTPs: {campaign_context['ttps']}")
    print(f"✓ Unique tools: {campaign_context['tools']}")
    print(f"✓ Target industries: {campaign_context['target_industries']}")
    print(f"✓ Affected systems: {campaign_context['behavior_patterns']['victim_count']}")

    # Extract features with campaign context
    features = extractor.extract_features(alerts[0], campaign_context=campaign_context)
    print(f"\n✓ Extracted campaign-level features")

    print("\n" + "=" * 60)


def example_5_model_training():
    """Example 5: Model training walkthrough"""
    print("=" * 60)
    print("Example 5: Model Training Walkthrough")
    print("=" * 60)

    print("\nTo train the attribution model:")
    print("\n1. Generate synthetic training data:")
    print("   python scripts/train_attribution_model.py --synthetic")

    print("\n2. Or use real data:")
    print("   python scripts/train_attribution_model.py --data training.json")

    print("\n3. Training data format:")
    print("""
   {
     "alerts": [
       {
         "ttps": ["T1003.001", "T1047"],
         "tools": ["mimikatz"],
         "target_industry": "government",
         ...
       }
     ],
     "labels": ["APT29", "APT28", ...]
   }
    """)

    print("\n4. Model outputs:")
    print("   - models/attribution/rf_classifier.pkl")
    print("   - models/attribution/gb_classifier.pkl")
    print("   - models/attribution/nn_classifier.pt")
    print("   - models/attribution/metadata.json")
    print("   - models/attribution/metrics.json")

    print("\n5. Load trained model:")
    print("""
   classifier = AttributionClassifier(feature_dim=500)
   classifier.load("models/attribution")
    """)

    print("\n" + "=" * 60)


def main():
    """Run all examples"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "Threat Actor Attribution Examples" + " " * 14 + "║")
    print("╚" + "=" * 58 + "╝")
    print()

    examples = [
        example_1_basic_attribution,
        example_2_ttp_embeddings,
        example_3_feature_extraction,
        example_4_campaign_detection,
        example_5_model_training,
    ]

    for i, example in enumerate(examples, 1):
        try:
            example()
            if i < len(examples):
                input("\nPress Enter to continue to next example...")
                print()
        except Exception as e:
            print(f"\n⚠ Example {i} failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("Examples complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Train the model: python scripts/train_attribution_model.py --synthetic")
    print("2. Start ML service: uvicorn src.api.server:app")
    print("3. Test API: curl http://localhost:8000/api/attribution/health")
    print("4. View docs: http://localhost:8000/docs")
    print()


if __name__ == "__main__":
    main()
