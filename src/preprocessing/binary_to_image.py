"""
Binary to Image conversion for Malware-SMELL.

Converts binary executable files to grayscale images for visual analysis.
This approach leverages the fact that malware variants belonging to the
same family have similar visual structure and textural characteristics.

Based on the visualization technique from:
- Nataraj et al., "Malware Images: Visualization and Automatic Classification", 2011
"""

import math
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def binary_to_image(
    binary_data: bytes,
    size: int = 64,
    width: Optional[int] = None,
) -> np.ndarray:
    """
    Convert binary data to a grayscale image.

    The binary is interpreted as a stream of unsigned 8-bit integers (0-255),
    which are reshaped into a 2D matrix forming a grayscale image.

    Args:
        binary_data: Raw binary content
        size: Target square image size (default 64x64)
        width: Optional fixed width (height calculated automatically)

    Returns:
        Numpy array of shape [size, size] with values in [0, 1]
    """
    # Convert bytes to numpy array of uint8
    byte_array = np.frombuffer(binary_data, dtype=np.uint8)

    if len(byte_array) == 0:
        # Return empty image for empty input
        return np.zeros((size, size), dtype=np.float32)

    # Calculate dimensions
    if width is not None:
        # Fixed width, calculate height
        height = math.ceil(len(byte_array) / width)
        target_shape = (height, width)
    else:
        # Square image
        side = int(math.ceil(math.sqrt(len(byte_array))))
        target_shape = (side, side)

    # Pad to fit target shape
    total_pixels = target_shape[0] * target_shape[1]
    if len(byte_array) < total_pixels:
        byte_array = np.pad(
            byte_array,
            (0, total_pixels - len(byte_array)),
            mode='constant',
            constant_values=0,
        )
    else:
        byte_array = byte_array[:total_pixels]

    # Reshape to 2D
    image = byte_array.reshape(target_shape)

    # Resize to target size if needed
    if target_shape != (size, size):
        pil_image = Image.fromarray(image, mode='L')
        pil_image = pil_image.resize((size, size), Image.Resampling.BILINEAR)
        image = np.array(pil_image)

    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0

    return image


def calculate_entropy(data: bytes) -> float:
    """
    Calculate Shannon entropy of binary data.

    Entropy measures the randomness/unpredictability of the data.
    Values range from 0 (completely uniform) to 8 (maximum entropy).

    High entropy (> 7.5) often indicates:
    - Packed/compressed files
    - Encrypted content
    - Random data

    Args:
        data: Binary data

    Returns:
        Entropy value in range [0, 8]
    """
    if len(data) == 0:
        return 0.0

    # Count byte frequencies
    byte_counts = np.zeros(256, dtype=np.int64)
    for byte in data:
        byte_counts[byte] += 1

    # Calculate probabilities
    total = len(data)
    probabilities = byte_counts[byte_counts > 0] / total

    # Calculate entropy
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return float(entropy)


def extract_pe_sections_image(
    binary_data: bytes,
    size: int = 64,
) -> Tuple[np.ndarray, dict]:
    """
    Extract and visualize PE file sections.

    Creates an image where different sections (text, data, etc.)
    are represented in different regions with metadata.

    Args:
        binary_data: PE file content
        size: Target image size

    Returns:
        Tuple of (image array, section metadata dict)
    """
    try:
        import pefile

        pe = pefile.PE(data=binary_data)

        sections_data = []
        metadata = {
            "sections": [],
            "is_dll": pe.is_dll(),
            "is_driver": pe.is_driver(),
        }

        for section in pe.sections:
            name = section.Name.decode('utf-8', errors='ignore').rstrip('\x00')
            data = section.get_data()
            entropy = calculate_entropy(data)

            sections_data.append({
                "name": name,
                "data": data,
                "entropy": entropy,
                "virtual_size": section.Misc_VirtualSize,
                "raw_size": section.SizeOfRawData,
            })

            metadata["sections"].append({
                "name": name,
                "entropy": entropy,
                "virtual_size": section.Misc_VirtualSize,
                "raw_size": section.SizeOfRawData,
            })

        # Create combined image from sections
        if sections_data:
            all_bytes = b''.join([s["data"] for s in sections_data])
            image = binary_to_image(all_bytes, size=size)
        else:
            image = binary_to_image(binary_data, size=size)

        return image, metadata

    except ImportError:
        # pefile not installed, fall back to basic conversion
        return binary_to_image(binary_data, size=size), {}
    except Exception:
        # PE parsing failed, fall back to basic conversion
        return binary_to_image(binary_data, size=size), {}


def binary_to_rgb_image(
    binary_data: bytes,
    size: int = 64,
) -> np.ndarray:
    """
    Convert binary to RGB image using byte-pair encoding.

    Maps pairs of consecutive bytes to RGB values, potentially
    capturing more structural information.

    Args:
        binary_data: Raw binary content
        size: Target square image size

    Returns:
        Numpy array of shape [size, size, 3] with values in [0, 1]
    """
    # Convert to numpy array
    byte_array = np.frombuffer(binary_data, dtype=np.uint8)

    if len(byte_array) < 3:
        return np.zeros((size, size, 3), dtype=np.float32)

    # Calculate dimensions
    num_pixels = size * size
    needed_bytes = num_pixels * 3

    # Pad or truncate
    if len(byte_array) < needed_bytes:
        byte_array = np.pad(
            byte_array,
            (0, needed_bytes - len(byte_array)),
            mode='constant',
            constant_values=0,
        )
    else:
        byte_array = byte_array[:needed_bytes]

    # Reshape to RGB image
    image = byte_array.reshape((size, size, 3))

    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0

    return image


def extract_header_image(
    binary_data: bytes,
    header_size: int = 4096,
    size: int = 64,
) -> np.ndarray:
    """
    Extract only the header portion of a binary for analysis.

    The header often contains the most distinguishing features
    between file types and malware families.

    Args:
        binary_data: Full binary content
        header_size: Number of bytes to extract from header
        size: Target image size

    Returns:
        Grayscale image of header region
    """
    header = binary_data[:header_size]
    return binary_to_image(header, size=size)


def binary_to_grayscale_image(
    binary_data: bytes,
    size: int = 64,
) -> np.ndarray:
    """
    Alias for binary_to_image that returns uint8 array for PIL compatibility.

    Args:
        binary_data: Raw binary content
        size: Target square image size

    Returns:
        Numpy array of shape [size, size] with uint8 values [0, 255]
    """
    image = binary_to_image(binary_data, size=size)
    # Convert back to uint8 for PIL compatibility
    return (image * 255).astype(np.uint8)
