"""Guards the pins that Phase 0 proved load-bearing."""
import numpy as np
import pandas as pd
import pytest


def test_numpy_is_below_2():
    assert np.__version__.startswith("1."), (
        f"numpy {np.__version__} breaks socceraction (np.string_ removed in 2.x)"
    )


def test_multimethod_is_below_2():
    from importlib.metadata import version
    mm_version = version("multimethod")
    major = int(mm_version.split(".")[0])
    assert major < 2, (
        f"multimethod {mm_version} removed `overload`; "
        "socceraction's pandera<0.18 requires it"
    )


def test_socceraction_spadl_imports():
    import socceraction.spadl as spadl
    assert hasattr(spadl, "config")


def test_socceraction_vaep_low_level_api_available():
    import socceraction.vaep.features as fs
    import socceraction.vaep.labels as lab
    import socceraction.vaep.formula as form
    assert callable(fs.gamestates)
    assert callable(lab.scores)
    assert callable(form.value)


def test_socceraction_version_is_pinned():
    import socceraction
    assert socceraction.__version__ == "1.5.3"


def test_pandas_is_2x():
    assert pd.__version__.startswith("2.")
