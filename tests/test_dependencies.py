"""
Test that required dependencies are installed and importable.

This test file verifies that all dependencies listed in pyproject.toml
can be successfully imported.
"""

import pytest


@pytest.mark.unit
def test_gguf_library_importable():
    """Test that gguf library can be imported (GGUF-01)."""
    try:
        import gguf
        assert hasattr(gguf, 'GGUFReader')
    except ImportError:
        pytest.fail("gguf library not installed - add 'gguf>=0.18.0' to pyproject.toml")


@pytest.mark.unit
def test_jinja2_library_importable():
    """Test that jinja2 library can be imported for AST analysis."""
    try:
        import jinja2
        assert hasattr(jinja2, 'Environment')
        assert hasattr(jinja2, 'TemplateSyntaxError')
    except ImportError:
        pytest.fail("jinja2 library not installed - add 'jinja2>=3.1.6' to pyproject.toml")
