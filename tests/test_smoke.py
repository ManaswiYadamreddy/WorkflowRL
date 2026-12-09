"""Smoke test: checks the package installs and imports. Replaced by real tests as we build."""

import workflowrl


def test_package_imports():
    assert workflowrl.__version__ == "0.1.0"
