"""
Byte-level importance analysis for binary malware.

Identifies which specific bytes and byte ranges contribute most to
malicious classification. Provides detailed analysis of:
- PE headers and sections
- Import tables
- String patterns
- Entropy regions
- Suspicious byte sequences
"""

import re
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

import numpy as np
import structlog

logger = structlog.get_logger()


class ByteImportanceAnalyzer:
    """
    Analyzer for byte-level importance in binary files.

    Combines SHAP/LIME importance scores with structural analysis
    to identify suspicious bytes and regions.
    """

    def __init__(self, model: Any):
        """
        Initialize byte importance analyzer.

        Args:
            model: Model instance for predictions
        """
        self.model = model

    def analyze(
        self,
        binary_data: bytes,
        shap_values: Optional[np.ndarray] = None,
        lime_weights: Optional[Dict[int, float]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze byte-level importance for a binary sample.

        Args:
            binary_data: Raw binary content
            shap_values: SHAP values from explainer (optional)
            lime_weights: LIME feature weights (optional)

        Returns:
            Dictionary with byte-level importance analysis
        """
        logger.info("Analyzing byte-level importance", binary_size=len(binary_data))

        # Extract structural features
        structure = self._analyze_structure(binary_data)

        # Calculate byte importance scores
        byte_scores = self._calculate_byte_scores(
            binary_data,
            shap_values,
            lime_weights,
        )

        # Identify suspicious regions
        suspicious_regions = self._identify_suspicious_regions(
            binary_data,
            byte_scores,
        )

        # Analyze PE-specific features if applicable
        pe_analysis = self._analyze_pe_features(binary_data, byte_scores)

        # Find suspicious strings
        suspicious_strings = self._find_suspicious_strings(binary_data, byte_scores)

        # Calculate entropy map
        entropy_map = self._calculate_entropy_map(binary_data)

        return {
            "byte_scores": byte_scores[:1000].tolist() if len(byte_scores) > 1000 else byte_scores.tolist(),  # Limit output
            "structure": structure,
            "suspicious_regions": suspicious_regions,
            "pe_analysis": pe_analysis,
            "suspicious_strings": suspicious_strings,
            "entropy_map": entropy_map,
            "overall_stats": {
                "mean_importance": float(byte_scores.mean()),
                "max_importance": float(byte_scores.max()),
                "min_importance": float(byte_scores.min()),
                "std_importance": float(byte_scores.std()),
            },
        }

    def _calculate_byte_scores(
        self,
        binary_data: bytes,
        shap_values: Optional[np.ndarray],
        lime_weights: Optional[Dict[int, float]],
    ) -> np.ndarray:
        """
        Calculate importance score for each byte.

        Combines SHAP values and LIME weights if available.
        Falls back to gradient-based importance.
        """
        byte_array = np.frombuffer(binary_data, dtype=np.uint8)
        scores = np.zeros(len(byte_array), dtype=np.float32)

        # If SHAP values provided, use them
        if shap_values is not None:
            # SHAP values might be for image pixels or latent features
            # Map them back to byte positions
            if len(shap_values) == len(byte_array):
                scores = np.abs(shap_values)
            else:
                # Interpolate SHAP values to byte positions
                scores = self._interpolate_to_bytes(shap_values, len(byte_array))

        # Add LIME weights if provided
        if lime_weights is not None:
            # LIME weights are for superpixels/segments
            # Map them to byte ranges
            lime_scores = self._map_lime_to_bytes(lime_weights, len(byte_array))
            scores = scores + lime_scores

        # If no explainability scores, use gradient-based importance
        if shap_values is None and lime_weights is None:
            scores = self._gradient_importance(binary_data)

        # Normalize scores to [0, 1]
        if scores.max() > 0:
            scores = scores / scores.max()

        return scores

    def _interpolate_to_bytes(
        self,
        values: np.ndarray,
        target_length: int,
    ) -> np.ndarray:
        """
        Interpolate feature values to byte positions.
        """
        from scipy.interpolate import interp1d

        if len(values) == 0:
            return np.zeros(target_length)

        # Create interpolation function
        x_original = np.linspace(0, target_length - 1, len(values))
        x_target = np.arange(target_length)

        # Use linear interpolation
        try:
            f = interp1d(
                x_original,
                np.abs(values),
                kind='linear',
                fill_value='extrapolate',
            )
            interpolated = f(x_target)
            return np.abs(interpolated)
        except Exception as e:
            logger.warning(f"Interpolation failed: {e}, using uniform distribution")
            return np.ones(target_length) * np.abs(values).mean()

    def _map_lime_to_bytes(
        self,
        lime_weights: Dict[int, float],
        byte_length: int,
    ) -> np.ndarray:
        """
        Map LIME superpixel weights to byte positions.

        Assumes superpixels divide bytes into equal chunks.
        """
        scores = np.zeros(byte_length)

        num_segments = len(lime_weights)
        if num_segments == 0:
            return scores

        chunk_size = byte_length // num_segments

        for segment_id, weight in lime_weights.items():
            start = segment_id * chunk_size
            end = min((segment_id + 1) * chunk_size, byte_length)
            scores[start:end] = abs(weight)

        return scores

    def _gradient_importance(self, binary_data: bytes) -> np.ndarray:
        """
        Calculate byte importance using gradient approximation.

        Perturbs each byte and measures prediction change.
        """
        byte_array = np.frombuffer(binary_data, dtype=np.uint8)
        scores = np.zeros(len(byte_array))

        # Get base prediction
        base_pred = self.model.predict(binary_data)
        base_score = base_pred.get("confidence", 0.5)

        # Sample subset of bytes (too expensive to do all)
        sample_size = min(100, len(byte_array))
        sample_indices = np.random.choice(
            len(byte_array),
            size=sample_size,
            replace=False,
        )

        for idx in sample_indices:
            # Flip byte
            modified = bytearray(binary_data)
            modified[idx] = 0xFF - modified[idx]

            # Get prediction
            try:
                perturbed_pred = self.model.predict(bytes(modified))
                perturbed_score = perturbed_pred.get("confidence", 0.5)

                # Calculate importance (absolute change)
                importance = abs(base_score - perturbed_score)
                scores[idx] = importance
            except Exception:
                scores[idx] = 0.0

        # Interpolate to non-sampled bytes
        if sample_size < len(byte_array):
            scores = self._interpolate_to_bytes(
                scores[sample_indices],
                len(byte_array),
            )

        return scores

    def _analyze_structure(self, binary_data: bytes) -> Dict[str, Any]:
        """
        Analyze binary structure (headers, sections, etc.).
        """
        structure = {
            "size": len(binary_data),
            "file_type": "unknown",
            "entropy": self._calculate_entropy(binary_data),
        }

        # Check if PE file
        if binary_data.startswith(b'MZ'):
            structure["file_type"] = "PE"
            try:
                pe_info = self._parse_pe_basic(binary_data)
                structure.update(pe_info)
            except Exception as e:
                logger.debug(f"PE parsing failed: {e}")

        # Check if ELF
        elif binary_data.startswith(b'\x7fELF'):
            structure["file_type"] = "ELF"

        # Check if Mach-O
        elif binary_data[:4] in [b'\xfe\xed\xfa\xce', b'\xfe\xed\xfa\xcf',
                                  b'\xce\xfa\xed\xfe', b'\xcf\xfa\xed\xfe']:
            structure["file_type"] = "Mach-O"

        return structure

    def _parse_pe_basic(self, binary_data: bytes) -> Dict[str, Any]:
        """
        Parse basic PE header information without pefile library.
        """
        pe_info = {}

        try:
            # Get PE offset (at 0x3C)
            pe_offset = int.from_bytes(binary_data[0x3C:0x3E], 'little')

            # Check PE signature
            if binary_data[pe_offset:pe_offset + 4] == b'PE\x00\x00':
                # Read machine type
                machine = int.from_bytes(
                    binary_data[pe_offset + 4:pe_offset + 6],
                    'little',
                )
                pe_info["machine"] = f"0x{machine:04x}"

                # Read number of sections
                num_sections = int.from_bytes(
                    binary_data[pe_offset + 6:pe_offset + 8],
                    'little',
                )
                pe_info["num_sections"] = num_sections

                # Read timestamp
                timestamp = int.from_bytes(
                    binary_data[pe_offset + 8:pe_offset + 12],
                    'little',
                )
                pe_info["timestamp"] = timestamp

        except Exception as e:
            logger.debug(f"Basic PE parsing failed: {e}")

        return pe_info

    def _identify_suspicious_regions(
        self,
        binary_data: bytes,
        byte_scores: np.ndarray,
        threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Identify contiguous regions with high importance scores.
        """
        suspicious = []

        # Find regions above threshold
        above_threshold = byte_scores > threshold
        in_region = False
        region_start = 0

        for i, is_suspicious in enumerate(above_threshold):
            if is_suspicious and not in_region:
                # Start new region
                region_start = i
                in_region = True
            elif not is_suspicious and in_region:
                # End region
                region_end = i
                region_scores = byte_scores[region_start:region_end]

                suspicious.append({
                    "byte_range": [region_start, region_end],
                    "size": region_end - region_start,
                    "mean_importance": float(region_scores.mean()),
                    "max_importance": float(region_scores.max()),
                    "bytes_preview": binary_data[region_start:min(region_start + 32, region_end)].hex(),
                })

                in_region = False

        # Handle region at end of file
        if in_region:
            region_scores = byte_scores[region_start:]
            suspicious.append({
                "byte_range": [region_start, len(binary_data)],
                "size": len(binary_data) - region_start,
                "mean_importance": float(region_scores.mean()),
                "max_importance": float(region_scores.max()),
                "bytes_preview": binary_data[region_start:min(region_start + 32, len(binary_data))].hex(),
            })

        # Sort by mean importance
        suspicious.sort(key=lambda x: x["mean_importance"], reverse=True)

        return suspicious[:20]  # Return top 20

    def _analyze_pe_features(
        self,
        binary_data: bytes,
        byte_scores: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze PE-specific features if binary is PE file.
        """
        if not binary_data.startswith(b'MZ'):
            return None

        try:
            import pefile

            pe = pefile.PE(data=binary_data)

            pe_analysis = {
                "is_dll": pe.is_dll(),
                "is_exe": pe.is_exe(),
                "is_driver": pe.is_driver(),
                "sections": [],
                "imports": [],
            }

            # Analyze sections
            for section in pe.sections:
                section_name = section.Name.decode('utf-8', errors='ignore').rstrip('\x00')
                section_start = section.PointerToRawData
                section_end = section_start + section.SizeOfRawData

                # Get importance scores for this section
                if section_end <= len(byte_scores):
                    section_scores = byte_scores[section_start:section_end]
                    mean_importance = float(section_scores.mean())
                else:
                    mean_importance = 0.0

                pe_analysis["sections"].append({
                    "name": section_name,
                    "virtual_address": section.VirtualAddress,
                    "size": section.SizeOfRawData,
                    "entropy": section.get_entropy(),
                    "mean_importance": mean_importance,
                })

            # Analyze imports
            if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
                for entry in pe.DIRECTORY_ENTRY_IMPORT[:10]:  # Limit to first 10
                    dll_name = entry.dll.decode('utf-8', errors='ignore')
                    suspicious_imports = []

                    for imp in entry.imports[:20]:  # Limit imports per DLL
                        if imp.name:
                            func_name = imp.name.decode('utf-8', errors='ignore')
                            # Check for suspicious functions
                            if self._is_suspicious_import(func_name):
                                suspicious_imports.append(func_name)

                    if suspicious_imports:
                        pe_analysis["imports"].append({
                            "dll": dll_name,
                            "suspicious_functions": suspicious_imports,
                        })

            return pe_analysis

        except ImportError:
            logger.debug("pefile not installed, skipping detailed PE analysis")
            return None
        except Exception as e:
            logger.debug(f"PE analysis failed: {e}")
            return None

    def _is_suspicious_import(self, function_name: str) -> bool:
        """Check if import function is suspicious."""
        suspicious_patterns = [
            'VirtualAlloc', 'VirtualProtect', 'WriteProcessMemory',
            'CreateRemoteThread', 'SetWindowsHook', 'GetProcAddress',
            'LoadLibrary', 'WinExec', 'ShellExecute', 'URLDownloadToFile',
            'InternetOpen', 'HttpSendRequest', 'CryptEncrypt', 'CryptDecrypt',
            'RegSetValue', 'RegCreateKey', 'CreateProcess', 'CreateService',
        ]

        return any(pattern.lower() in function_name.lower() for pattern in suspicious_patterns)

    def _find_suspicious_strings(
        self,
        binary_data: bytes,
        byte_scores: np.ndarray,
        min_length: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Find suspicious strings in binary with their importance scores.
        """
        # Extract printable strings
        strings = self._extract_strings(binary_data, min_length)

        suspicious_strings = []

        for string_data in strings:
            string_text = string_data["string"]
            offset = string_data["offset"]
            length = len(string_text)

            # Get importance score for this string region
            if offset + length <= len(byte_scores):
                string_scores = byte_scores[offset:offset + length]
                mean_importance = float(string_scores.mean())
            else:
                mean_importance = 0.0

            # Check if string is suspicious
            is_suspicious = self._is_suspicious_string(string_text)

            if is_suspicious or mean_importance > 0.5:
                suspicious_strings.append({
                    "string": string_text[:100],  # Truncate long strings
                    "offset": offset,
                    "length": length,
                    "mean_importance": mean_importance,
                    "suspicious_reason": self._get_suspicious_reason(string_text),
                })

        # Sort by importance
        suspicious_strings.sort(key=lambda x: x["mean_importance"], reverse=True)

        return suspicious_strings[:30]  # Return top 30

    def _extract_strings(
        self,
        binary_data: bytes,
        min_length: int = 4,
    ) -> List[Dict[str, Any]]:
        """Extract printable ASCII strings from binary."""
        strings = []

        # ASCII strings
        ascii_pattern = b'[\x20-\x7E]{%d,}' % min_length
        for match in re.finditer(ascii_pattern, binary_data):
            strings.append({
                "string": match.group().decode('ascii'),
                "offset": match.start(),
                "encoding": "ascii",
            })

        # Unicode strings (UTF-16LE)
        unicode_pattern = b'(?:[\x20-\x7E]\x00){%d,}' % min_length
        for match in re.finditer(unicode_pattern, binary_data):
            try:
                decoded = match.group().decode('utf-16le')
                strings.append({
                    "string": decoded,
                    "offset": match.start(),
                    "encoding": "utf-16le",
                })
            except:
                pass

        return strings

    def _is_suspicious_string(self, string: str) -> bool:
        """Check if string contains suspicious patterns."""
        suspicious_patterns = [
            r'http[s]?://',
            r'cmd\.exe',
            r'powershell',
            r'\\\\\.\\pipe',
            r'HKEY_',
            r'SOFTWARE\\',
            r'encrypt',
            r'decrypt',
            r'ransomware',
            r'payload',
            r'exploit',
            r'shellcode',
            r'backdoor',
            r'\.dll',
            r'\.exe',
            r'bitcoin',
            r'wallet',
        ]

        return any(re.search(pattern, string, re.IGNORECASE) for pattern in suspicious_patterns)

    def _get_suspicious_reason(self, string: str) -> str:
        """Get reason why string is suspicious."""
        if re.search(r'http[s]?://', string, re.IGNORECASE):
            return "URL/network communication"
        if re.search(r'cmd\.exe|powershell', string, re.IGNORECASE):
            return "Command execution"
        if re.search(r'HKEY_|SOFTWARE\\', string, re.IGNORECASE):
            return "Registry access"
        if re.search(r'encrypt|decrypt|ransomware', string, re.IGNORECASE):
            return "Encryption/ransomware"
        if re.search(r'exploit|shellcode|backdoor', string, re.IGNORECASE):
            return "Exploit/malware terminology"

        return "High importance score"

    def _calculate_entropy_map(
        self,
        binary_data: bytes,
        window_size: int = 256,
    ) -> List[Dict[str, Any]]:
        """
        Calculate entropy map (entropy per window).

        High entropy regions may indicate packing/encryption.
        """
        entropy_map = []

        for i in range(0, len(binary_data), window_size):
            window = binary_data[i:i + window_size]
            entropy = self._calculate_entropy(window)

            entropy_map.append({
                "byte_range": [i, min(i + window_size, len(binary_data))],
                "entropy": float(entropy),
                "classification": self._classify_entropy(entropy),
            })

        return entropy_map

    def _calculate_entropy(self, data: bytes) -> float:
        """Calculate Shannon entropy of data."""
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

    def _classify_entropy(self, entropy: float) -> str:
        """Classify entropy value."""
        if entropy < 3.0:
            return "very_low"
        elif entropy < 5.0:
            return "low"
        elif entropy < 6.5:
            return "medium"
        elif entropy < 7.5:
            return "high"
        else:
            return "very_high"
