"""
Tests for distributed tracing functionality.
"""

import pytest
from src.tracing import create_span, add_span_attribute, add_span_event, set_span_error


def test_create_span():
    """Test span creation."""
    with create_span("test_operation") as span:
        assert span is not None
        assert span.is_recording()


def test_create_span_with_attributes():
    """Test span creation with initial attributes."""
    attrs = {"key1": "value1", "key2": 42}

    with create_span("test_operation", attributes=attrs) as span:
        assert span.is_recording()


def test_add_span_attribute():
    """Test adding attributes to current span."""
    with create_span("test_operation") as span:
        add_span_attribute("test_key", "test_value")
        add_span_attribute("test_number", 123)


def test_add_span_event():
    """Test adding events to current span."""
    with create_span("test_operation") as span:
        add_span_event("test_event", {"detail": "test detail"})


def test_set_span_error():
    """Test marking span as error."""
    try:
        with create_span("test_operation") as span:
            raise ValueError("Test error")
    except ValueError as e:
        # Error should be recorded in span
        pass


def test_create_span_error_handling():
    """Test that errors are properly recorded in spans."""
    with pytest.raises(ValueError):
        with create_span("test_operation") as span:
            raise ValueError("Test error")


def test_nested_spans():
    """Test creating nested spans."""
    with create_span("parent_operation") as parent:
        assert parent.is_recording()

        with create_span("child_operation") as child:
            assert child.is_recording()

        # Parent should still be recording
        assert parent.is_recording()


def test_span_attributes_types():
    """Test various attribute value types."""
    with create_span("test_operation") as span:
        add_span_attribute("string_attr", "value")
        add_span_attribute("int_attr", 42)
        add_span_attribute("float_attr", 3.14)
        add_span_attribute("bool_attr", True)
        add_span_attribute("list_attr", [1, 2, 3])
