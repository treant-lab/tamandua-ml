#!/usr/bin/env python3
"""
Download malware samples from public sources for training.

Sources:
- MalwareBazaar (abuse.ch) - recent samples
- VirusShare (if credentials provided)
- Local benign samples from system
- Synthetic data for testing

Usage:
    python download_dataset.py --output ./data/samples --count 1000
    python download_dataset.py --dataset malimg --local_file /path/to/malimg.zip --output_dir data/
    python download_dataset.py --dataset synthetic --output_dir data/ --synthetic_count 500
    python download_dataset.py --dataset malwarebazaar --output_dir data/ --count 100
"""

import argparse
import os
import sys
import shutil
import urllib.request
import zipfile
import tarfile
import hashlib
import logging
import json
import io
from pathlib import Path
from typing import Optional, List, Dict
import random
import platform

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MALWAREBAZAAR_API = "https://mb-api.abuse.ch/api/v1/"

# Dataset URLs and metadata
DATASETS = {
    "malimg": {
        "description": "Malimg dataset - 25 malware families visualized as images",
        "url": None,  # Malimg requires manual download due to licensing
        "instructions": """
Malimg dataset requires manual download:
1. Visit: https://www.kaggle.com/datasets/keerthicheepurupalli/malimg-dataset
2. Download malimg_dataset.zip
3. Run: python download_dataset.py --dataset malimg --local_file /path/to/malimg_dataset.zip
        """,
        "families": [
            "Adialer.C", "Agent.FYI", "Allaple.A", "Allaple.L", "Alueron.gen!J",
            "Autorun.K", "C2LOP.P", "C2LOP.gen!g", "Dialplatform.B", "Dontovo.A",
            "Fakerean", "Instantaccess", "Lolyda.AA1", "Lolyda.AA2", "Lolyda.AA3",
            "Lolyda.AT", "Malex.gen!J", "Obfuscator.AD", "Rbot!gen", "Skintrim.N",
            "Swizzor.gen!E", "Swizzor.gen!I", "VB.AT", "Wintrim.BX", "Yuner.A"
        ]
    },
    "ember": {
        "description": "EMBER dataset - 1M PE files with features extracted",
        "url": "https://ember.elastic.co/ember_dataset_2018_2.tar.bz2",
        "size_gb": 8.5,
        "type": "features"  # Pre-extracted features, not raw binaries
    }
}


def compute_sha256(file_path: str) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA256 hash of bytes."""
    return hashlib.sha256(data).hexdigest()


def download_malwarebazaar_samples(output_dir: Path, count: int = 100) -> List[str]:
    """
    Download recent malware samples from MalwareBazaar.

    Note: Downloads are password-protected zips with password 'infected'.
    Use with caution in sandboxed environments only.

    Args:
        output_dir: Directory to save samples
        count: Number of samples to download

    Returns:
        List of downloaded file paths
    """
    try:
        import requests
    except ImportError:
        logger.error("requests library required. Install with: pip install requests")
        return []

    malware_dir = output_dir / "malware"
    malware_dir.mkdir(parents=True, exist_ok=True)

    downloaded = []
    logger.info(f"Querying MalwareBazaar for {count} recent samples...")

    try:
        # Query for recent samples
        response = requests.post(
            f"{MALWAREBAZAAR_API}",
            data={"query": "get_recent", "selector": "100"},
            timeout=60
        )

        if response.status_code != 200:
            logger.error(f"MalwareBazaar API returned status {response.status_code}")
            return []

        data = response.json()
        if data.get("query_status") != "ok":
            logger.error(f"MalwareBazaar query failed: {data.get('query_status')}")
            return []

        samples = data.get("data", [])[:count]
        logger.info(f"Found {len(samples)} samples, downloading...")

        for i, sample in enumerate(samples):
            sha256 = sample.get("sha256_hash")
            if not sha256:
                continue

            output_path = malware_dir / f"{sha256}.bin"
            if output_path.exists():
                logger.debug(f"Sample {sha256[:8]}... already exists, skipping")
                downloaded.append(str(output_path))
                continue

            try:
                # Download the sample
                dl_response = requests.post(
                    f"{MALWAREBAZAAR_API}",
                    data={"query": "get_file", "sha256_hash": sha256},
                    timeout=120
                )

                if dl_response.status_code == 200 and len(dl_response.content) > 0:
                    # MalwareBazaar returns password-protected zips
                    try:
                        with zipfile.ZipFile(io.BytesIO(dl_response.content)) as zf:
                            # Extract with password 'infected'
                            for name in zf.namelist():
                                content = zf.read(name, pwd=b"infected")
                                with open(output_path, 'wb') as f:
                                    f.write(content)
                                downloaded.append(str(output_path))
                                break
                    except zipfile.BadZipFile:
                        # Some samples are returned as raw bytes
                        with open(output_path, 'wb') as f:
                            f.write(dl_response.content)
                        downloaded.append(str(output_path))

                    if (i + 1) % 10 == 0:
                        logger.info(f"Downloaded {i + 1}/{len(samples)} samples")

            except Exception as e:
                logger.warning(f"Failed to download {sha256[:8]}...: {e}")

    except Exception as e:
        logger.error(f"MalwareBazaar API error: {e}")

    logger.info(f"Downloaded {len(downloaded)} malware samples")
    return downloaded


def collect_benign_samples(output_dir: Path, count: int = 100) -> List[str]:
    """
    Collect benign samples from system directories.

    Collects PE files from standard Windows directories or ELF files from Linux.
    These are assumed to be benign system files.

    Args:
        output_dir: Directory to save samples
        count: Maximum number of samples to collect

    Returns:
        List of collected file paths
    """
    goodware_dir = output_dir / "goodware"
    goodware_dir.mkdir(parents=True, exist_ok=True)

    collected = []

    # Determine system directories based on platform
    if platform.system() == "Windows":
        source_dirs = [
            Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")),
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")),
        ]
        extensions = {'.exe', '.dll'}
        max_size = 10 * 1024 * 1024  # 10 MB limit
    elif platform.system() == "Linux":
        source_dirs = [
            Path("/usr/bin"),
            Path("/usr/sbin"),
            Path("/usr/lib"),
        ]
        extensions = set()  # Check ELF magic instead
        max_size = 10 * 1024 * 1024
    elif platform.system() == "Darwin":  # macOS
        source_dirs = [
            Path("/usr/bin"),
            Path("/usr/sbin"),
            Path("/Applications"),
        ]
        extensions = set()
        max_size = 10 * 1024 * 1024
    else:
        logger.warning(f"Unsupported platform: {platform.system()}")
        return []

    logger.info(f"Collecting benign samples from system directories...")

    for source_dir in source_dirs:
        if not source_dir.exists():
            continue

        try:
            for root, dirs, files in os.walk(source_dir):
                if len(collected) >= count:
                    break

                for filename in files:
                    if len(collected) >= count:
                        break

                    filepath = Path(root) / filename

                    try:
                        # Skip if too large
                        if filepath.stat().st_size > max_size:
                            continue

                        # Check extension on Windows
                        if extensions and filepath.suffix.lower() not in extensions:
                            continue

                        # Read file and compute hash
                        with open(filepath, 'rb') as f:
                            data = f.read()

                        # Check for valid executable magic bytes
                        if platform.system() == "Windows":
                            if not data.startswith(b'MZ'):
                                continue
                        else:
                            # Check for ELF or Mach-O
                            if not (data.startswith(b'\x7fELF') or
                                    data.startswith(b'\xfe\xed\xfa') or
                                    data.startswith(b'\xcf\xfa\xed\xfe')):
                                continue

                        # Save with hash as filename
                        sha256 = compute_sha256_bytes(data)
                        output_path = goodware_dir / f"{sha256}.bin"

                        if not output_path.exists():
                            with open(output_path, 'wb') as f:
                                f.write(data)
                            collected.append(str(output_path))

                    except (PermissionError, OSError):
                        continue

        except PermissionError:
            continue

    logger.info(f"Collected {len(collected)} benign samples")
    return collected


def download_file(url: str, output_path: str, show_progress: bool = True) -> bool:
    """Download a file with progress indicator."""
    try:
        logger.info(f"Downloading from {url}")

        def progress_hook(count, block_size, total_size):
            if show_progress and total_size > 0:
                percent = int(count * block_size * 100 / total_size)
                print(f"\rProgress: {percent}%", end='', flush=True)

        urllib.request.urlretrieve(url, output_path, reporthook=progress_hook)
        print()  # New line after progress
        logger.info(f"Downloaded to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return False


def extract_archive(archive_path: str, output_dir: str) -> bool:
    """Extract zip or tar archive."""
    try:
        logger.info(f"Extracting {archive_path} to {output_dir}")
        os.makedirs(output_dir, exist_ok=True)

        if archive_path.endswith('.zip'):
            with zipfile.ZipFile(archive_path, 'r') as zf:
                zf.extractall(output_dir)
        elif archive_path.endswith(('.tar.gz', '.tgz', '.tar.bz2')):
            with tarfile.open(archive_path, 'r:*') as tf:
                tf.extractall(output_dir)
        else:
            logger.error(f"Unsupported archive format: {archive_path}")
            return False

        logger.info("Extraction complete")
        return True
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        return False


def prepare_malimg_dataset(local_file: str, output_dir: str) -> bool:
    """
    Prepare Malimg dataset for training.

    Malimg contains images of malware binaries organized by family.
    We need to:
    1. Extract the archive
    2. Organize into malware/ directory (all are malware)
    3. Optionally download/create goodware samples
    """
    logger.info("Preparing Malimg dataset")

    # Extract archive
    temp_dir = os.path.join(output_dir, "temp_malimg")
    if not extract_archive(local_file, temp_dir):
        return False

    # Create output directories
    malware_dir = os.path.join(output_dir, "malware")
    goodware_dir = os.path.join(output_dir, "goodware")
    os.makedirs(malware_dir, exist_ok=True)
    os.makedirs(goodware_dir, exist_ok=True)

    # Find and copy malware samples
    sample_count = 0
    for root, dirs, files in os.walk(temp_dir):
        for file in files:
            if file.endswith(('.png', '.jpg', '.jpeg')):
                # Get family name from directory
                family = os.path.basename(root)
                src_path = os.path.join(root, file)
                dst_path = os.path.join(malware_dir, f"{family}_{file}")

                # For Malimg images, we need to convert them back to binary-like format
                # or use them directly as grayscale images
                shutil.copy2(src_path, dst_path)
                sample_count += 1

    logger.info(f"Copied {sample_count} malware samples")

    # Create synthetic goodware samples for training
    # In production, you would use real goodware binaries
    logger.info("Creating synthetic goodware samples for balanced training")
    create_synthetic_goodware(goodware_dir, sample_count // 2)

    # Cleanup temp directory
    shutil.rmtree(temp_dir)

    logger.info(f"Dataset prepared in {output_dir}")
    return True


def create_synthetic_goodware(output_dir: str, count: int) -> None:
    """
    Create synthetic goodware samples for training.

    In production, replace this with:
    1. Clean system binaries (from Windows/System32)
    2. Known-good applications
    3. Open source compiled binaries
    """
    logger.info(f"Creating {count} synthetic goodware samples")

    for i in range(count):
        # Create random binary-like data with patterns typical of clean executables
        size = random.randint(5000, 50000)

        # Create structured data resembling PE headers and code
        data = bytearray()

        # MZ header
        data.extend(b'MZ')
        data.extend(os.urandom(58))

        # PE signature location
        data.extend(b'\x00' * 4)

        # Random but structured data
        for _ in range(size // 64):
            # Mix of code-like patterns and random data
            if random.random() > 0.5:
                # Code-like pattern
                data.extend(bytes([0x55, 0x8B, 0xEC, 0x83, 0xEC]))  # Common x86 prologue
                data.extend(os.urandom(11))
            else:
                # String-like data
                text = f"Sample string {i}_{random.randint(0, 1000)}\x00"
                data.extend(text.encode('utf-8', errors='ignore'))
                data.extend(os.urandom(16 - len(text) % 16))

        # Pad to size
        while len(data) < size:
            data.append(0)

        file_path = os.path.join(output_dir, f"goodware_sample_{i:05d}.bin")
        with open(file_path, 'wb') as f:
            f.write(data)

    logger.info(f"Created {count} synthetic goodware samples")


def prepare_custom_dataset(malware_dir: str, goodware_dir: str, output_dir: str) -> bool:
    """
    Prepare a custom dataset from user-provided directories.
    """
    logger.info("Preparing custom dataset")

    output_malware = os.path.join(output_dir, "malware")
    output_goodware = os.path.join(output_dir, "goodware")
    os.makedirs(output_malware, exist_ok=True)
    os.makedirs(output_goodware, exist_ok=True)

    # Copy malware samples
    if malware_dir and os.path.exists(malware_dir):
        for file in os.listdir(malware_dir):
            src = os.path.join(malware_dir, file)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(output_malware, file))
        logger.info(f"Copied malware samples from {malware_dir}")

    # Copy goodware samples
    if goodware_dir and os.path.exists(goodware_dir):
        for file in os.listdir(goodware_dir):
            src = os.path.join(goodware_dir, file)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(output_goodware, file))
        logger.info(f"Copied goodware samples from {goodware_dir}")

    # Count samples
    malware_count = len(os.listdir(output_malware))
    goodware_count = len(os.listdir(output_goodware))

    logger.info(f"Dataset prepared: {malware_count} malware, {goodware_count} goodware samples")

    if malware_count == 0:
        logger.warning("No malware samples found!")
    if goodware_count == 0:
        logger.warning("No goodware samples found! Training may be imbalanced.")

    return True


def generate_family_mapping(output_dir: str) -> None:
    """Generate a JSON file mapping sample names to malware families."""
    import json

    malware_dir = os.path.join(output_dir, "malware")
    if not os.path.exists(malware_dir):
        return

    family_mapping = {}
    for file in os.listdir(malware_dir):
        # Extract family from filename (e.g., "Adialer.C_sample1.bin" -> "Adialer.C")
        parts = file.split('_')
        if len(parts) > 1:
            family = parts[0]
            family_mapping[file] = family
        else:
            family_mapping[file] = "unknown"

    output_file = os.path.join(output_dir, "family_mapping.json")
    with open(output_file, 'w') as f:
        json.dump(family_mapping, f, indent=2)

    logger.info(f"Family mapping saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare malware datasets for training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Prepare Malimg dataset (requires manual download first)
  python download_dataset.py --dataset malimg --local_file ~/Downloads/malimg.zip --output_dir data/

  # Prepare custom dataset
  python download_dataset.py --dataset custom --malware_dir /path/to/malware --goodware_dir /path/to/goodware --output_dir data/

  # Create synthetic training data (for testing pipeline)
  python download_dataset.py --dataset synthetic --output_dir data/ --synthetic_count 1000

  # Download from MalwareBazaar (requires internet and sandbox environment)
  python download_dataset.py --dataset malwarebazaar --output_dir data/ --count 100

  # Collect benign samples from system
  python download_dataset.py --dataset system --output_dir data/ --count 200
        """
    )

    parser.add_argument("--dataset", type=str, required=True,
                        choices=["malimg", "ember", "custom", "synthetic", "malwarebazaar", "system"],
                        help="Dataset to download/prepare")
    parser.add_argument("--output_dir", type=str, default="data",
                        help="Output directory for prepared dataset")
    parser.add_argument("--output", type=str,
                        help="Alias for --output_dir")
    parser.add_argument("--local_file", type=str,
                        help="Local file path for datasets requiring manual download")
    parser.add_argument("--malware_dir", type=str,
                        help="Directory containing malware samples (for custom dataset)")
    parser.add_argument("--goodware_dir", type=str,
                        help="Directory containing goodware samples (for custom dataset)")
    parser.add_argument("--synthetic_count", type=int, default=1000,
                        help="Number of synthetic samples to generate per class")
    parser.add_argument("--count", type=int, default=100,
                        help="Number of samples to download/collect")

    args = parser.parse_args()

    # Handle output directory alias
    if args.output:
        args.output_dir = args.output

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset == "malimg":
        if not args.local_file:
            print(DATASETS["malimg"]["instructions"])
            return

        if not os.path.exists(args.local_file):
            logger.error(f"File not found: {args.local_file}")
            return

        prepare_malimg_dataset(args.local_file, args.output_dir)
        generate_family_mapping(args.output_dir)

    elif args.dataset == "ember":
        logger.info("EMBER dataset contains pre-extracted features, not raw binaries.")
        logger.info("For Malware-SMELL training, we need raw binary files.")
        logger.info("Consider using Malimg or a custom dataset instead.")

    elif args.dataset == "custom":
        if not args.malware_dir:
            logger.error("--malware_dir is required for custom dataset")
            return

        prepare_custom_dataset(args.malware_dir, args.goodware_dir, args.output_dir)
        generate_family_mapping(args.output_dir)

    elif args.dataset == "synthetic":
        logger.info(f"Generating synthetic dataset with {args.synthetic_count} samples per class")

        malware_dir = os.path.join(args.output_dir, "malware")
        goodware_dir = os.path.join(args.output_dir, "goodware")
        os.makedirs(malware_dir, exist_ok=True)
        os.makedirs(goodware_dir, exist_ok=True)

        # Create synthetic malware (random high-entropy data)
        logger.info("Creating synthetic malware samples (high entropy)...")
        for i in range(args.synthetic_count):
            size = random.randint(10000, 100000)
            data = os.urandom(size)  # Random bytes = high entropy
            path = os.path.join(malware_dir, f"malware_{i:05d}.bin")
            with open(path, 'wb') as f:
                f.write(data)

        # Create synthetic goodware (structured, lower entropy)
        logger.info("Creating synthetic goodware samples (structured)...")
        create_synthetic_goodware(goodware_dir, args.synthetic_count)

        logger.info(f"Synthetic dataset created in {args.output_dir}")

    elif args.dataset == "malwarebazaar":
        logger.warning("CAUTION: Downloading real malware samples. Use only in isolated/sandbox environments!")
        output_path = Path(args.output_dir)
        downloaded = download_malwarebazaar_samples(output_path, count=args.count)

        if downloaded:
            # Also collect benign samples for balance
            logger.info("Collecting benign samples for balanced training...")
            collect_benign_samples(output_path, count=len(downloaded))
            generate_family_mapping(args.output_dir)
        else:
            logger.warning("No malware samples downloaded. Creating synthetic samples instead...")
            # Fallback to synthetic
            malware_dir = os.path.join(args.output_dir, "malware")
            goodware_dir = os.path.join(args.output_dir, "goodware")
            os.makedirs(malware_dir, exist_ok=True)
            os.makedirs(goodware_dir, exist_ok=True)

            for i in range(args.count):
                size = random.randint(10000, 100000)
                data = os.urandom(size)
                path = os.path.join(malware_dir, f"malware_{i:05d}.bin")
                with open(path, 'wb') as f:
                    f.write(data)

            create_synthetic_goodware(goodware_dir, args.count)

    elif args.dataset == "system":
        logger.info(f"Collecting {args.count} benign samples from system directories")
        output_path = Path(args.output_dir)
        collected = collect_benign_samples(output_path, count=args.count)
        logger.info(f"Collected {len(collected)} benign samples")

        # Create synthetic malware for contrast
        malware_dir = os.path.join(args.output_dir, "malware")
        os.makedirs(malware_dir, exist_ok=True)
        logger.info("Creating synthetic malware samples for contrast...")
        for i in range(len(collected)):
            size = random.randint(10000, 100000)
            data = os.urandom(size)
            path = os.path.join(malware_dir, f"malware_{i:05d}.bin")
            with open(path, 'wb') as f:
                f.write(data)

    logger.info("Done!")


if __name__ == "__main__":
    main()
