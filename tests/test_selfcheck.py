import importlib

from voxscribe import __main__ as cli
from voxscribe import selfcheck


def test_all_native_modules_load():
    assert selfcheck.find_problem() is None


def test_check_flag_exits_zero(capsys):
    assert cli.main(["--check"]) == 0
    assert "installed" in capsys.readouterr().out


def _fail_on(name, exc):
    real = importlib.import_module

    def fake(mod, *args, **kwargs):
        if mod == name:
            raise exc
        return real(mod, *args, **kwargs)

    return fake


def test_missing_vc_runtime_on_windows_is_explained(monkeypatch):
    monkeypatch.setattr(selfcheck.sys, "platform", "win32")
    monkeypatch.setattr(
        selfcheck.importlib,
        "import_module",
        _fail_on("ctranslate2", ImportError("DLL load failed while importing _ext")),
    )
    msg = selfcheck.find_problem()
    assert "Visual C++ Runtime" in msg
    assert selfcheck.VC_REDIST_URL in msg


def test_other_failures_suggest_reinstall(monkeypatch):
    monkeypatch.setattr(
        selfcheck.importlib, "import_module", _fail_on("av", ImportError("no module named av"))
    )
    msg = selfcheck.find_problem()
    assert "install command again" in msg
    assert "Visual C++" not in msg


def test_cli_exits_with_error_when_a_part_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(
        selfcheck.importlib, "import_module", _fail_on("onnxruntime", OSError("broken"))
    )
    assert cli.main(["--check"]) == 2
    assert "cannot start" in capsys.readouterr().err


def test_unexpected_import_errors_are_caught(monkeypatch):
    monkeypatch.setattr(
        selfcheck.importlib,
        "import_module",
        _fail_on("sentencepiece", RuntimeError("module compiled against a different API")),
    )
    msg = selfcheck.find_problem()
    assert "install command again" in msg
    assert "sentencepiece" in msg
