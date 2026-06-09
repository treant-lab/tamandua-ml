"""
Multi-format binary parser for malware analysis.

Supports:
- PE (Windows) - already handled by existing code
- ELF (Linux) - new
- Mach-O (macOS) - new
- Scripts (PowerShell, VBS, JScript, Python, Bash) - new

Each format extracts features compatible with the ML pipeline:
- Raw bytes for ByteTransformer
- Structural features for the ensemble
- Entropy measurements per section
"""

import struct
import math
from typing import Dict, List, Optional, Tuple, BinaryIO
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class BinaryFormat(Enum):
    PE = "pe"
    ELF = "elf"
    MACHO = "macho"
    SCRIPT = "script"
    UNKNOWN = "unknown"


@dataclass
class SectionInfo:
    name: str
    offset: int
    size: int
    virtual_size: int
    entropy: float
    executable: bool
    writable: bool


@dataclass
class BinaryFeatures:
    """Format-agnostic binary features for ML pipeline."""
    format: BinaryFormat
    raw_bytes: bytes  # First N bytes for ByteTransformer
    file_size: int
    entry_point: int
    sections: List[SectionInfo] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    exports: List[str] = field(default_factory=list)
    strings_count: int = 0
    avg_entropy: float = 0.0
    max_entropy: float = 0.0
    is_packed: bool = False
    has_overlay: bool = False
    import_hash: str = ""  # imphash equivalent
    # Script-specific
    script_type: Optional[str] = None
    suspicious_patterns: List[str] = field(default_factory=list)


def calculate_entropy(data: bytes) -> float:
    """Calculate Shannon entropy of a byte sequence."""
    if not data:
        return 0.0
    freq = [0] * 256
    for b in data:
        freq[b] += 1
    length = len(data)
    entropy = 0.0
    for count in freq:
        if count > 0:
            p = count / length
            entropy -= p * math.log2(p)
    return entropy


def detect_format(data: bytes) -> BinaryFormat:
    """Detect binary format from magic bytes."""
    if len(data) < 4:
        return BinaryFormat.UNKNOWN

    # PE: MZ header
    if data[:2] == b'MZ':
        return BinaryFormat.PE

    # ELF: \x7fELF
    if data[:4] == b'\x7fELF':
        return BinaryFormat.ELF

    # Mach-O: various magic numbers
    magic32 = struct.unpack('<I', data[:4])[0] if len(data) >= 4 else 0
    if magic32 in (0xFEEDFACE, 0xFEEDFACF, 0xCEFAEDFE, 0xCFFAEDFE, 0xCAFEBABE):
        return BinaryFormat.MACHO

    # Script detection
    text_start = data[:512].decode('utf-8', errors='ignore').lower()
    if text_start.startswith('#!') or 'powershell' in text_start or \
       'import ' in text_start or '<script' in text_start or \
       'function ' in text_start or 'dim ' in text_start:
        return BinaryFormat.SCRIPT

    return BinaryFormat.UNKNOWN


def parse_elf(data: bytes, max_bytes: int = 2048) -> BinaryFeatures:
    """Parse ELF binary and extract features."""
    features = BinaryFeatures(
        format=BinaryFormat.ELF,
        raw_bytes=data[:max_bytes],
        file_size=len(data),
        entry_point=0,
    )

    if len(data) < 64:
        return features

    # ELF header
    ei_class = data[4]  # 1=32bit, 2=64bit
    ei_data = data[5]   # 1=little-endian, 2=big-endian
    endian = '<' if ei_data == 1 else '>'

    if ei_class == 2:  # 64-bit
        e_entry = struct.unpack(f'{endian}Q', data[24:32])[0]
        e_shoff = struct.unpack(f'{endian}Q', data[40:48])[0]
        e_shentsize = struct.unpack(f'{endian}H', data[58:60])[0]
        e_shnum = struct.unpack(f'{endian}H', data[60:62])[0]
        e_shstrndx = struct.unpack(f'{endian}H', data[62:64])[0]
    else:  # 32-bit
        e_entry = struct.unpack(f'{endian}I', data[24:28])[0]
        e_shoff = struct.unpack(f'{endian}I', data[32:36])[0]
        e_shentsize = struct.unpack(f'{endian}H', data[46:48])[0]
        e_shnum = struct.unpack(f'{endian}H', data[48:50])[0]
        e_shstrndx = struct.unpack(f'{endian}H', data[50:52])[0]

    features.entry_point = e_entry

    # Parse section headers
    if e_shoff > 0 and e_shoff < len(data):
        # Get string table for section names
        strtab_offset = 0
        if e_shstrndx < e_shnum:
            strtab_hdr_off = e_shoff + e_shstrndx * e_shentsize
            if ei_class == 2 and strtab_hdr_off + 64 <= len(data):
                strtab_offset = struct.unpack(f'{endian}Q', data[strtab_hdr_off + 24:strtab_hdr_off + 32])[0]
            elif strtab_hdr_off + 40 <= len(data):
                strtab_offset = struct.unpack(f'{endian}I', data[strtab_hdr_off + 16:strtab_hdr_off + 20])[0]

        for i in range(min(e_shnum, 64)):  # Limit sections
            off = e_shoff + i * e_shentsize
            if off + e_shentsize > len(data):
                break

            if ei_class == 2:
                sh_name = struct.unpack(f'{endian}I', data[off:off+4])[0]
                sh_type = struct.unpack(f'{endian}I', data[off+4:off+8])[0]
                sh_flags = struct.unpack(f'{endian}Q', data[off+8:off+16])[0]
                sh_addr = struct.unpack(f'{endian}Q', data[off+16:off+24])[0]
                sh_offset = struct.unpack(f'{endian}Q', data[off+24:off+32])[0]
                sh_size = struct.unpack(f'{endian}Q', data[off+32:off+40])[0]
            else:
                sh_name = struct.unpack(f'{endian}I', data[off:off+4])[0]
                sh_type = struct.unpack(f'{endian}I', data[off+4:off+8])[0]
                sh_flags = struct.unpack(f'{endian}I', data[off+8:off+12])[0]
                sh_addr = struct.unpack(f'{endian}I', data[off+12:off+16])[0]
                sh_offset = struct.unpack(f'{endian}I', data[off+16:off+20])[0]
                sh_size = struct.unpack(f'{endian}I', data[off+20:off+24])[0]

            # Get section name from string table
            name = ""
            if strtab_offset > 0 and strtab_offset + sh_name < len(data):
                name_end = data.index(b'\x00', strtab_offset + sh_name) if b'\x00' in data[strtab_offset + sh_name:strtab_offset + sh_name + 256] else strtab_offset + sh_name + 32
                name = data[strtab_offset + sh_name:name_end].decode('ascii', errors='ignore')

            # Calculate section entropy
            sec_data = data[sh_offset:sh_offset + min(sh_size, len(data) - sh_offset)] if sh_offset < len(data) else b''
            entropy = calculate_entropy(sec_data) if sec_data else 0.0

            SHF_EXECINSTR = 0x4
            SHF_WRITE = 0x1

            section = SectionInfo(
                name=name,
                offset=sh_offset,
                size=sh_size,
                virtual_size=sh_size,
                entropy=entropy,
                executable=bool(sh_flags & SHF_EXECINSTR),
                writable=bool(sh_flags & SHF_WRITE),
            )
            features.sections.append(section)

    # Calculate aggregate entropy
    if features.sections:
        entropies = [s.entropy for s in features.sections if s.size > 0]
        if entropies:
            features.avg_entropy = sum(entropies) / len(entropies)
            features.max_entropy = max(entropies)
            features.is_packed = features.max_entropy > 7.5

    return features


def parse_macho(data: bytes, max_bytes: int = 2048) -> BinaryFeatures:
    """Parse Mach-O binary and extract features."""
    features = BinaryFeatures(
        format=BinaryFormat.MACHO,
        raw_bytes=data[:max_bytes],
        file_size=len(data),
        entry_point=0,
    )

    if len(data) < 28:
        return features

    magic = struct.unpack('<I', data[:4])[0]

    is_64 = magic in (0xFEEDFACF, 0xCFFAEDFE)
    is_swap = magic in (0xCEFAEDFE, 0xCFFAEDFE)
    endian = '>' if is_swap else '<'

    hdr_size = 32 if is_64 else 28
    if len(data) < hdr_size:
        return features

    ncmds = struct.unpack(f'{endian}I', data[16:20])[0]

    # Parse load commands to find segments
    offset = hdr_size
    for _ in range(min(ncmds, 128)):
        if offset + 8 > len(data):
            break

        cmd = struct.unpack(f'{endian}I', data[offset:offset+4])[0]
        cmdsize = struct.unpack(f'{endian}I', data[offset+4:offset+8])[0]

        if cmdsize < 8 or offset + cmdsize > len(data):
            break

        LC_SEGMENT_64 = 0x19
        LC_SEGMENT = 0x01
        LC_MAIN = 0x80000028

        if cmd == LC_MAIN and offset + 16 <= len(data):
            features.entry_point = struct.unpack(f'{endian}Q', data[offset+8:offset+16])[0]

        if (cmd == LC_SEGMENT_64 and is_64) or (cmd == LC_SEGMENT and not is_64):
            seg_name = data[offset+8:offset+24].split(b'\x00')[0].decode('ascii', errors='ignore')

            if is_64 and offset + 72 <= len(data):
                seg_vmaddr = struct.unpack(f'{endian}Q', data[offset+24:offset+32])[0]
                seg_vmsize = struct.unpack(f'{endian}Q', data[offset+32:offset+40])[0]
                seg_fileoff = struct.unpack(f'{endian}Q', data[offset+40:offset+48])[0]
                seg_filesize = struct.unpack(f'{endian}Q', data[offset+48:offset+56])[0]
                seg_maxprot = struct.unpack(f'{endian}I', data[offset+56:offset+60])[0]
                seg_initprot = struct.unpack(f'{endian}I', data[offset+60:offset+64])[0]
            elif offset + 56 <= len(data):
                seg_vmaddr = struct.unpack(f'{endian}I', data[offset+24:offset+28])[0]
                seg_vmsize = struct.unpack(f'{endian}I', data[offset+28:offset+32])[0]
                seg_fileoff = struct.unpack(f'{endian}I', data[offset+32:offset+36])[0]
                seg_filesize = struct.unpack(f'{endian}I', data[offset+36:offset+40])[0]
                seg_maxprot = struct.unpack(f'{endian}I', data[offset+40:offset+44])[0]
                seg_initprot = struct.unpack(f'{endian}I', data[offset+44:offset+48])[0]
            else:
                offset += cmdsize
                continue

            VM_PROT_EXECUTE = 0x04
            VM_PROT_WRITE = 0x02

            sec_data = data[seg_fileoff:seg_fileoff + min(seg_filesize, len(data) - seg_fileoff)] if seg_fileoff < len(data) else b''
            entropy = calculate_entropy(sec_data)

            section = SectionInfo(
                name=seg_name,
                offset=seg_fileoff,
                size=seg_filesize,
                virtual_size=seg_vmsize,
                entropy=entropy,
                executable=bool(seg_initprot & VM_PROT_EXECUTE),
                writable=bool(seg_initprot & VM_PROT_WRITE),
            )
            features.sections.append(section)

        offset += cmdsize

    if features.sections:
        entropies = [s.entropy for s in features.sections if s.size > 0]
        if entropies:
            features.avg_entropy = sum(entropies) / len(entropies)
            features.max_entropy = max(entropies)
            features.is_packed = features.max_entropy > 7.5

    return features


def parse_script(data: bytes, max_bytes: int = 4096) -> BinaryFeatures:
    """Analyze script files for suspicious patterns."""
    import re

    features = BinaryFeatures(
        format=BinaryFormat.SCRIPT,
        raw_bytes=data[:max_bytes],
        file_size=len(data),
        entry_point=0,
    )

    text = data.decode('utf-8', errors='ignore')
    text_lower = text.lower()

    # Detect script type
    if text.startswith('#!'):
        shebang = text.split('\n')[0]
        if 'python' in shebang:
            features.script_type = 'python'
        elif 'bash' in shebang or 'sh' in shebang:
            features.script_type = 'bash'
        elif 'perl' in shebang:
            features.script_type = 'perl'
    elif 'powershell' in text_lower or '$env:' in text_lower or 'invoke-' in text_lower:
        features.script_type = 'powershell'
    elif 'wscript' in text_lower or 'dim ' in text_lower:
        features.script_type = 'vbscript'
    elif 'var ' in text_lower and ('wscript' in text_lower or 'activexobject' in text_lower):
        features.script_type = 'jscript'

    # Suspicious patterns
    suspicious = {
        'base64_decode': r'(?:base64|frombase64|convert.*base64|atob\s*\()',
        'invoke_expression': r'(?:invoke-expression|iex\s|eval\s*\()',
        'download': r'(?:downloadstring|downloadfile|wget|curl|invoke-webrequest|net\.webclient)',
        'reflection': r'(?:reflection\.assembly|add-type|dynamicmethod|typebuilder)',
        'process_injection': r'(?:virtualalloc|writeprocessmemory|createremotethread|ntcreatethreadex)',
        'amsi_bypass': r'(?:amsiinitfailed|amsiutils|amsiscanbuffer)',
        'encoded_command': r'(?:-enc\s|-encodedcommand\s)',
        'obfuscation': r'(?:\$\{[^}]+\}|\-join|\[char\]\d|string\s*\.\s*replace)',
        'credential_access': r'(?:mimikatz|sekurlsa|logonpasswords|sam\s+dump|lsadump)',
        'persistence': r'(?:schtasks|at\s+\d|new-scheduledtask|registry.*run\b)',
        'shellcode': r'(?:shellcode|msfvenom|0x[0-9a-f]{2}(?:,\s*0x[0-9a-f]{2}){10,})',
    }

    for name, pattern in suspicious.items():
        if re.search(pattern, text_lower):
            features.suspicious_patterns.append(name)

    features.avg_entropy = calculate_entropy(data)
    features.max_entropy = features.avg_entropy
    features.is_packed = len(features.suspicious_patterns) >= 3

    return features


def extract_features(data: bytes, max_bytes: int = 2048) -> BinaryFeatures:
    """Auto-detect format and extract features."""
    fmt = detect_format(data)

    if fmt == BinaryFormat.ELF:
        return parse_elf(data, max_bytes)
    elif fmt == BinaryFormat.MACHO:
        return parse_macho(data, max_bytes)
    elif fmt == BinaryFormat.SCRIPT:
        return parse_script(data, max_bytes)
    elif fmt == BinaryFormat.PE:
        # PE parsing exists in the main codebase - return basic features
        return BinaryFeatures(
            format=BinaryFormat.PE,
            raw_bytes=data[:max_bytes],
            file_size=len(data),
            entry_point=0,
            avg_entropy=calculate_entropy(data),
        )
    else:
        return BinaryFeatures(
            format=BinaryFormat.UNKNOWN,
            raw_bytes=data[:max_bytes],
            file_size=len(data),
            entry_point=0,
            avg_entropy=calculate_entropy(data),
        )
