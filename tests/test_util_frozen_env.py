"""Tests for gptme.util.frozen_env."""

import pytest

from gptme.util.frozen_env import restore_user_env, restore_user_env_if_frozen

APPDIR = "/tmp/.mount_gptmeAbC"


def test_pyinstaller_library_path_is_removed():
    env = {
        "_PYI_APPLICATION_HOME_DIR": "/tmp/_MEI1",
        "LD_LIBRARY_PATH": "/tmp/_MEI1",
        "PATH": "/usr/bin:/bin",
    }
    restore_user_env(env)
    assert "LD_LIBRARY_PATH" not in env
    assert env["PATH"] == "/usr/bin:/bin"


def test_users_own_library_path_comes_back():
    env = {
        "_PYI_APPLICATION_HOME_DIR": "/tmp/_MEI1",
        "LD_LIBRARY_PATH": "/tmp/_MEI1:/opt/cuda/lib",
        "LD_LIBRARY_PATH_ORIG": "/opt/cuda/lib",
    }
    restore_user_env(env)
    assert env["LD_LIBRARY_PATH"] == "/opt/cuda/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env


def test_appimage_entries_are_removed():
    # Values as the shell tool saw them in gptme_0.40.0_amd64.AppImage.
    env = {
        "APPDIR": APPDIR,
        "APPIMAGE": "/home/ann/gptme.AppImage",
        "_PYI_APPLICATION_HOME_DIR": "/tmp/_MEI1",
        "LD_LIBRARY_PATH": f"/tmp/_MEI1:{APPDIR}/usr/lib/:",
        "LD_LIBRARY_PATH_ORIG": f"{APPDIR}/usr/lib/:{APPDIR}/lib64/:",
        "PYTHONHOME": f"{APPDIR}/usr/",
        "PYTHONPATH": f"{APPDIR}/usr/share/pyshared/:",
        "PATH": f"{APPDIR}/usr/bin/:{APPDIR}/bin/:/usr/local/bin:/usr/bin",
        "XDG_DATA_DIRS": f"{APPDIR}/usr/share/:{APPDIR}/usr/share:/usr/share:",
        "GTK_EXE_PREFIX": f"{APPDIR}//usr",
        "HOME": "/home/ann",
    }
    restore_user_env(env)
    assert env == {
        "APPDIR": APPDIR,
        "APPIMAGE": "/home/ann/gptme.AppImage",
        "_PYI_APPLICATION_HOME_DIR": "/tmp/_MEI1",
        "PYINSTALLER_RESET_ENVIRONMENT": "1",
        "PATH": "/usr/local/bin:/usr/bin",
        "XDG_DATA_DIRS": "/usr/share",
        "HOME": "/home/ann",
    }


def test_other_pyinstaller_programs_start_fresh():
    env = {"_PYI_APPLICATION_HOME_DIR": "/tmp/_MEI1", "PATH": "/usr/bin"}
    restore_user_env(env)
    assert env["PYINSTALLER_RESET_ENVIRONMENT"] == "1"


def test_unfrozen_environment_gets_no_reset_marker():
    env = {"APPDIR": APPDIR, "PATH": "/usr/bin"}
    restore_user_env(env)
    assert "PYINSTALLER_RESET_ENVIRONMENT" not in env


def test_users_own_empty_entry_stays():
    # AppRun prepends "$APPDIR/usr/bin/:"; the user's "::" is the current directory.
    env = {"APPDIR": APPDIR, "PATH": f"{APPDIR}/usr/bin/::/home/ann/bin::/usr/bin"}
    restore_user_env(env)
    assert env["PATH"] == "/home/ann/bin::/usr/bin"


def test_similar_directory_and_other_values_stay():
    env = {
        "APPDIR": APPDIR,
        "PATH": f"{APPDIR}-other/bin::/usr/bin",
        "NOTE": f"see {APPDIR}/readme",
    }
    before = dict(env)
    restore_user_env(env)
    assert env == before


@pytest.mark.parametrize("frozen", [False, True])
def test_only_frozen_builds_are_touched(monkeypatch, frozen):
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("sys.frozen", frozen, raising=False)
    # A copy, so that the real environment of the test run stays as it is.
    env = {"APPDIR": APPDIR, "PYTHONHOME": f"{APPDIR}/usr/"}
    monkeypatch.setattr("os.environ", env)
    restore_user_env_if_frozen()
    assert ("PYTHONHOME" in env) is not frozen
