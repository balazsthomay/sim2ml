"""Tests for core dataclasses."""

import numpy as np

from sim2ml._types import (
    FieldInfo,
    GridResult,
    PointCloudResult,
    SimulationResult,
    ValidationIssue,
    ValidationReport,
)


class TestFieldInfo:
    def test_immutable(self):
        fi = FieldInfo(name="pressure", location="point", num_components=1)
        assert fi.name == "pressure"
        assert fi.location == "point"
        assert fi.num_components == 1

    def test_vector_field(self):
        fi = FieldInfo(name="velocity", location="cell", num_components=3)
        assert fi.num_components == 3
        assert fi.location == "cell"


class TestGridResult:
    def test_channels_first(self):
        data = np.zeros((4, 32, 32, 32))
        mask = np.ones((32, 32, 32), dtype=bool)
        gr = GridResult(
            data=data,
            mask=mask,
            field_names=["pressure", "velocity"],
            channel_map={"pressure": slice(0, 1), "velocity": slice(1, 4)},
            resolution=(32, 32, 32),
            bounds=np.array([[0, 1], [0, 1], [0, 1]]),
        )
        assert gr.data.shape[0] == 4  # channels first
        assert gr.channel_map["pressure"] == slice(0, 1)


class TestValidationReport:
    def test_is_valid_no_errors(self):
        report = ValidationReport(
            issues=[
                ValidationIssue(severity="warning", check="nan", message="warn"),
                ValidationIssue(severity="info", check="stats", message="info"),
            ]
        )
        assert report.is_valid

    def test_is_invalid_with_error(self):
        report = ValidationReport(
            issues=[
                ValidationIssue(severity="error", check="nan", message="bad"),
            ]
        )
        assert not report.is_valid

    def test_summary(self):
        report = ValidationReport(
            issues=[
                ValidationIssue(severity="error", check="nan", message="e"),
                ValidationIssue(severity="warning", check="range", message="w"),
                ValidationIssue(severity="info", check="stats", message="i"),
            ]
        )
        assert "[FAIL]" in report.summary()
        assert "1 errors" in report.summary()
