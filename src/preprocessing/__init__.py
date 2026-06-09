"""
Preprocessing module for Malware-SMELL.

Provides functions for converting binary executables to images
for visual malware analysis.
"""

from src.preprocessing.binary_to_image import (
    binary_to_image,
    binary_to_grayscale_image,
    binary_to_rgb_image,
    calculate_entropy,
    extract_header_image,
    extract_pe_sections_image,
)

__all__ = [
    "binary_to_image",
    "binary_to_grayscale_image",
    "binary_to_rgb_image",
    "calculate_entropy",
    "extract_header_image",
    "extract_pe_sections_image",
]
