"""The loaded libvsag_c must match the C API version pyvsag is written for."""

import pyvsag
from pyvsag._lib import EXPECTED_C_API_VERSION


def test_loaded_library_matches_expected_c_api_version():
    # pyvsag._lib is the cffi library object, so this asks the loaded library directly.
    assert pyvsag._lib.vsag_c_api_version() == EXPECTED_C_API_VERSION
