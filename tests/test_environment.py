"""The environment carries the engines the redesigned study's operators call.

These tests fail, rather than skip, when ESMF is missing: the engine tests in
``test_study_operators.py`` skip without xesmf, and a suite that is green only
because they skipped is not green. The Pixi environment (``pixi.toml``,
``pixi.lock``) is the test and CI environment; the engine-free ``uv.lock``
environment is for the course notebooks.
"""

from __future__ import annotations

from importlib.metadata import version

import h5py
from packaging.version import Version

from terraroute.study.operators.geographic import engine_versions


def test_engines_are_installed_at_the_pinned_floors():
    assert Version(version("xesmf")) >= Version("0.9")
    assert Version(version("esmpy")) >= Version("8.9")
    assert Version(version("pyresample")) >= Version("1.35")


def test_recorded_engine_versions_are_the_installed_ones():
    import esmpy
    import pyresample
    import xesmf

    recorded = engine_versions()
    assert recorded["xesmf"] == xesmf.__version__
    assert recorded["esmpy"] == esmpy.__version__
    assert recorded["pyresample"] == pyresample.__version__
    assert "absent" not in recorded.values()


def test_h5py_runs_against_the_hdf5_it_was_built_with():
    # A PyPI h5py wheel on top of conda-forge's HDF5 warns about a version
    # mismatch at import; the manifest takes h5py from conda-forge so the two agree.
    assert h5py.version.hdf5_version_tuple == h5py.h5.get_libversion()
