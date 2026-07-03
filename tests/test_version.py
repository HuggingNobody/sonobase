import sonobase


def test_version_is_nonempty_string():
    assert isinstance(sonobase.__version__, str)
    assert sonobase.__version__


def test_version_is_importable_from_submodule():
    from sonobase.version import __version__

    assert __version__ == sonobase.__version__
