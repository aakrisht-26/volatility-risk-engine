"""The package imports and reports its version."""

from volrisk import __version__


def test_package_is_importable() -> None:
    assert __version__ == "0.1.0"
