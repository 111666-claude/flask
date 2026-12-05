"""Atomic, validated loading of the CLI configuration group (UID 1125).

The ``flask`` CLI can be given several configuration sources (repeatable
``--config`` files plus the dotenv chain and the environment). The whole
group must be parsed and validated before the application is created, the
merged result must be committed in one step, and any failure must leave no
half-configured application, cached app, listener, or thread behind. A failed
attempt must be repeatable and a corrected group must succeed afterwards.

Configuration source precedence is fixed and observable:

    Flask defaults < earlier --config files < later --config files
    < same-named environment variables (JSON-coerced)

Secret values are masked deterministically in the config helper,
``Config.__repr__``, and the ``flask config`` command output. The existing
CLI surface (``--app``, ``-e/--env-file``, ``--debug``, ``run``, one-shot
commands) and error categories remain unchanged.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from click.testing import CliRunner

import flask
from flask import Flask
from flask.cli import cli as global_cli
from flask.cli import FlaskGroup
from flask.cli import ScriptInfo
from flask.config import Config
from flask.config import is_sensitive_config_key
from flask.config import load_config_group
from flask.config import mask_config
from flask.config import mask_secret

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def write_config(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


GOOD_A = """\
GREETING = "from-a"
SHARED = "a-value"
SECRET_KEY = "secret-from-a"
COUNT = 1
"""

GOOD_B = """\
GREETING = "from-b"
SHARED = "b-value"
API_TOKEN = "tok_b_0000_secret"
SECRET_KEY = "secret-from-b"
COUNT = 2
"""

BAD = """\
GREETING = "broken"
raise RuntimeError("config-boom-secret-xyz")
"""


def make_group(create_app=None) -> FlaskGroup:
    return FlaskGroup(create_app=create_app or (lambda: Flask("uid1125")))


# ---------------------------------------------------------------------------
# Secret masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "SECRET_KEY",
        "SECRET_KEY_FALLBACKS",
        "MY_SECRET",
        "CLIENT_SECRET",
        "PASSWORD",
        "DB_PASSWORD",
        "PASSWD",
        "PWD",
        "AUTH_TOKEN",
        "API_TOKEN",
        "API_KEY",
        "APIKEY",
        "ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "PRIVATE_KEY",
        "ENCRYPTION_KEY",
        "SIGNING_KEY",
        "CREDENTIALS",
        "db_credentials",
    ],
)
def test_sensitive_keys_detected(key):
    assert is_sensitive_config_key(key)


@pytest.mark.parametrize(
    "key",
    [
        "GREETING",
        "DEBUG",
        "SERVER_NAME",
        "TOKENIZER",
        "API_VERSION",
        "PUBLIC_KEY",
        "SESSION_COOKIE_NAME",
        "MAX_CONTENT_LENGTH",
    ],
)
def test_non_sensitive_keys_not_detected(key):
    assert not is_sensitive_config_key(key)


def test_prefix_style_secret_keys_are_masked():
    # Conservative masking: any conventional secret token used as a prefix
    # (e.g. PASSWORD_HASH_ALGORITHM) is redacted rather than leaked.
    assert is_sensitive_config_key("PASSWORD_HASH_ALGORITHM")
    assert is_sensitive_config_key("TOKEN_COUNT")


def test_mask_config_is_deterministic_and_recursive():
    config = {
        "SECRET_KEY": "super-secret-value",
        "SECRET_KEY_FALLBACKS": ["old-key-1", "old-key-2"],
        "API_TOKEN": "tok_abc",
        "GREETING": "hello",
        "DATABASE": {"PASSWORD": "db-pw", "HOST": "db.example"},
        "BACKENDS": [{"TOKEN": "t1"}, {"TOKEN": "t2"}],
        "EMPTY_SECRET": None,
    }

    first = mask_config(config)
    second = mask_config(config)

    # Stable across calls and does not mutate the input.
    assert first == second
    assert config["SECRET_KEY"] == "super-secret-value"

    assert first["SECRET_KEY"] == "***"
    assert first["API_TOKEN"] == "***"
    # A sensitive top-level key masks even list values wholesale.
    assert first["SECRET_KEY_FALLBACKS"] == "***"
    # Unset stays unset rather than being replaced by a marker.
    assert first["EMPTY_SECRET"] is None
    # Nested secrets are redacted while ordinary nested values survive.
    assert first["DATABASE"] == {"PASSWORD": "***", "HOST": "db.example"}
    assert first["BACKENDS"] == [{"TOKEN": "***"}, {"TOKEN": "***"}]
    assert first["GREETING"] == "hello"

    rendered = json.dumps(first, default=str)
    for leaked in ("super-secret-value", "tok_abc", "db-pw", "t1", "t2", "old-key-1"):
        assert leaked not in rendered


def test_mask_secret_handles_scalars_and_collections():
    assert mask_secret("plain") == "***"
    assert mask_secret([1, "x"]) == ["***", "***"]
    # Mappings are masked key-aware via mask_config.
    assert mask_secret({"SECRET": 1}) == {"SECRET": "***"}
    assert mask_secret({"A": 1}) == {"A": 1}
    assert mask_secret(("a",)) == ("***",)
    assert mask_secret(set()) == set()


def test_config_repr_never_renders_secrets():
    config = Config("/tmp", {"SECRET_KEY": "repr-secret-123", "GREETING": "hi"})

    text = repr(config)

    assert "repr-secret-123" not in text
    assert "'***'" in text
    assert "GREETING" in text and "'hi'" in text


def test_flask_top_level_exports_masking_helpers():
    assert flask.mask_config is mask_config
    assert flask.mask_secret is mask_secret
    assert flask.is_sensitive_config_key is is_sensitive_config_key


# ---------------------------------------------------------------------------
# Atomic group resolution at the config layer
# ---------------------------------------------------------------------------


def test_load_config_group_precedence_and_env_override(tmp_path, monkeypatch):
    a = write_config(tmp_path / "a.py", GOOD_A)
    b = write_config(tmp_path / "b.py", GOOD_B)

    monkeypatch.setenv("GREETING", "env-wins")
    monkeypatch.setenv("COUNT", "7")  # JSON-coerced to int

    staged = load_config_group([a, b], env_overrides=True)

    # Later file wins over earlier file.
    assert staged["GREETING"] == "from-b" or staged["GREETING"] == "env-wins"
    assert staged["SHARED"] == "b-value"
    assert staged["SECRET_KEY"] == "secret-from-b"
    # Same-named environment variable overrides the merged file value and
    # JSON values are coerced like Config.from_prefixed_env.
    assert staged["GREETING"] == "env-wins"
    assert staged["COUNT"] == 7
    assert isinstance(staged["COUNT"], int)
    # Env override only touches keys that the group defined.
    assert "PATH" not in staged


def test_load_config_group_without_env_override_keeps_files(tmp_path, monkeypatch):
    a = write_config(tmp_path / "a.py", GOOD_A)
    monkeypatch.setenv("GREETING", "env-wins")

    staged = load_config_group([a], env_overrides=False)

    assert staged["GREETING"] == "from-a"


def test_load_config_group_parses_every_file_before_returning(tmp_path):
    good = write_config(tmp_path / "good.py", GOOD_A)
    bad = write_config(tmp_path / "bad.py", BAD)

    with pytest.raises(RuntimeError, match="config-boom-secret-xyz"):
        load_config_group([good, bad])

    # The staging object is internal to the call; a fresh successful group
    # still loads from the good file.
    staged = load_config_group([good])
    assert staged["GREETING"] == "from-a"


def test_config_from_group_is_atomic_on_failure(tmp_path):
    config = Config(tmp_path)
    config["KEEP"] = "yes"
    before = dict(config)

    good = write_config(tmp_path / "good.py", GOOD_A)
    bad = write_config(tmp_path / "bad.py", BAD)

    with pytest.raises(RuntimeError, match="config-boom-secret-xyz"):
        config.from_group([good, bad])

    # No partial merge from the good file survived the failed group.
    assert dict(config) == before
    assert "GREETING" not in config
    assert "SECRET_KEY" not in config

    # The same group path retried with corrected sources commits atomically.
    better = write_config(tmp_path / "better.py", GOOD_B)
    assert config.from_group([good, better]) is True
    assert config["GREETING"] == "from-b"
    assert config["SHARED"] == "b-value"
    assert config["KEEP"] == "yes"


def test_config_from_group_env_overrides(tmp_path, monkeypatch):
    config = Config(tmp_path)
    f = write_config(tmp_path / "c.py", 'GREETING = "file"\n')
    monkeypatch.setenv("GREETING", "environment")

    config.from_group([f], env_overrides=True)

    assert config["GREETING"] == "environment"


def test_config_from_group_supports_json_and_toml(tmp_path):
    json_file = write_config(
        tmp_path / "c.json",
        json.dumps({"GREETING": "json", "API_TOKEN": "json-token"}),
    )
    toml_file = tmp_path / "c.toml"
    toml_file.write_text('GREETING = "toml"\nCOUNT = 3\n', encoding="utf-8")

    config = Config(tmp_path)
    config.from_group([json_file, toml_file])

    # TOML is later and overrides the JSON greeting.
    assert config["GREETING"] == "toml"
    assert config["COUNT"] == 3
    # JSON-only key survives.
    assert config["API_TOKEN"] == "json-token"


def test_config_from_group_silent_missing_file(tmp_path):
    config = Config(tmp_path)
    config["KEEP"] = True

    assert config.from_group([tmp_path / "missing.py"], silent=True) is True
    assert dict(config) == {"KEEP": True}

    with pytest.raises(OSError):
        config.from_group([tmp_path / "missing.py"], silent=False)


# ---------------------------------------------------------------------------
# ScriptInfo integration: stage config before creating the app
# ---------------------------------------------------------------------------


def test_scriptinfo_stages_config_before_calling_factory(tmp_path):
    bad = write_config(tmp_path / "bad.py", BAD)
    created = []

    def factory():
        created.append(True)
        return Flask("uid1125")

    info = ScriptInfo(create_app=factory, config_files=[bad])

    with pytest.raises(RuntimeError, match="config-boom-secret-xyz"):
        info.load_app()

    # Validation of the whole group happens before the factory is invoked.
    assert created == []
    # Nothing is cached, so a retry starts clean.
    assert info._loaded_app is None


def test_scriptinfo_commits_group_and_caches_single_app(tmp_path):
    a = write_config(tmp_path / "a.py", GOOD_A)
    b = write_config(tmp_path / "b.py", GOOD_B)

    info = ScriptInfo(create_app=lambda: Flask("uid1125"), config_files=[a, b])

    app = info.load_app()
    assert app is info._loaded_app
    assert app.config["GREETING"] == "from-b"
    assert app.config["SHARED"] == "b-value"
    assert app.config["API_TOKEN"] == "tok_b_0000_secret"

    # Repeated calls return the same published app (existing contract).
    assert info.load_app() is app


def test_scriptinfo_failed_group_can_be_corrected_and_retried(tmp_path):
    a = write_config(tmp_path / "a.py", GOOD_A)
    bad = write_config(tmp_path / "bad.py", BAD)
    b = write_config(tmp_path / "b.py", GOOD_B)

    info = ScriptInfo(create_app=lambda: Flask("uid1125"), config_files=[a, bad])

    with pytest.raises(RuntimeError):
        info.load_app()
    assert info._loaded_app is None

    # A repeated attempt with a corrected group must not be masked by any
    # half-updated state from the failed attempt.
    info.config_files = [a, b]
    app = info.load_app()
    assert app.config["GREETING"] == "from-b"

    # The app keeps serving requests after the earlier failure.
    client = app.test_client()
    app.add_url_rule("/ping", endpoint="ping", view_func=lambda: "pong")
    assert client.get("/ping").status_code == 200
    assert client.get("/ping").data == b"pong"


def test_scriptinfo_failed_factory_leaves_no_cache_and_retry_succeeds():
    calls = {"n": 0}

    def flaky_factory():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("factory-boom")
        return Flask("uid1125")

    info = ScriptInfo(create_app=flaky_factory)

    with pytest.raises(ValueError, match="factory-boom"):
        info.load_app()
    assert info._loaded_app is None

    app = info.load_app()
    assert calls["n"] == 2
    assert isinstance(app, Flask)
    assert info.load_app() is app


def test_scriptinfo_without_config_files_behaves_as_before():
    info = ScriptInfo(create_app=lambda: Flask("plain"))
    app = info.load_app()
    assert app.name == "plain"


def test_config_resolution_starts_no_background_threads(tmp_path):
    files = [
        write_config(tmp_path / "a.py", GOOD_A),
        write_config(tmp_path / "b.json", json.dumps({"GREETING": "json"})),
    ]
    before = threading.active_count()
    info = ScriptInfo(create_app=lambda: Flask("threads"), config_files=files)
    info.load_app()
    # The atomic parse/commit path is purely synchronous and starts no
    # watcher, server thread, or worker.
    assert threading.active_count() == before


# ---------------------------------------------------------------------------
# CLI option wiring and the masked ``config`` command
# ---------------------------------------------------------------------------


def test_cli_config_option_applies_group_and_masks_output(tmp_path, runner):
    a = write_config(tmp_path / "a.py", GOOD_A)
    b = write_config(tmp_path / "b.py", GOOD_B)
    group = make_group()

    result = runner.invoke(
        group,
        ["--config", str(a), "--config", str(b), "config"],
    )

    assert result.exit_code == 0, result.output
    assert "GREETING = 'from-b'" in result.output
    assert "SHARED = 'b-value'" in result.output
    # Secrets are never rendered literally.
    assert "tok_b_0000_secret" not in result.output
    assert "secret-from-b" not in result.output
    assert "secret-from-a" not in result.output
    assert "SECRET_KEY = '***'" in result.output
    assert "API_TOKEN = '***'" in result.output


@pytest.mark.parametrize(
    "args",
    [
        lambda b: ["-c", str(b), "config", "show"],
        lambda b: ["--config-file", str(b), "config", "show"],
        lambda b: ["--config", str(b), "config", "show", "--format", "json"],
        lambda b: ["--config", str(b), "config"],
    ],
)
def test_cli_config_aliases_and_group_position(tmp_path, runner, args):
    b = write_config(tmp_path / "b.py", GOOD_B)
    group = make_group()

    result = runner.invoke(group, args(b))

    assert result.exit_code == 0, result.output
    assert "from-b" in result.output
    assert "tok_b_0000_secret" not in result.output


def test_cli_config_option_registered_on_run_command(tmp_path, runner):
    b = write_config(tmp_path / "b.py", GOOD_B)
    group = make_group()

    # The flag is accepted after the ``run`` subcommand as well.
    result = runner.invoke(group, ["run", "--config", str(b), "--help"])
    assert result.exit_code == 0, result.output
    assert "--config" in result.output

    # An unknown option after ``config show`` is still a usage error (the
    # option is a startup/source option, not a display option).
    result = runner.invoke(group, ["config", "show", "--config", str(b)])
    assert result.exit_code == 2
    assert "No such option" in result.output


def test_cli_config_show_json_is_masked_and_parseable(tmp_path, runner):
    b = write_config(tmp_path / "b.py", GOOD_B)
    group = make_group()

    result = runner.invoke(
        group,
        ["--config", str(b), "config", "show", "--format", "json"],
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["GREETING"] == "from-b"
    assert data["SECRET_KEY"] == "***"
    assert data["API_TOKEN"] == "***"
    assert "tok_b_0000_secret" not in result.output


def test_cli_config_no_mask_opt_in_reveals_values(tmp_path, runner):
    b = write_config(tmp_path / "b.py", GOOD_B)
    group = make_group()

    result = runner.invoke(
        group,
        ["--config", str(b), "config", "show", "--no-mask"],
    )

    assert result.exit_code == 0, result.output
    assert "SECRET_KEY = 'secret-from-b'" in result.output
    assert "API_TOKEN = 'tok_b_0000_secret'" in result.output


def test_cli_bad_config_fails_command_with_original_error(tmp_path, runner):
    bad = write_config(tmp_path / "bad.py", BAD)
    group = make_group()

    result = runner.invoke(group, ["--config", str(bad), "config"])

    assert result.exit_code == 1
    assert result.exception is not None
    assert isinstance(result.exception, RuntimeError)
    assert "config-boom-secret-xyz" in str(result.exception)


def test_cli_bad_config_fails_one_shot_route_command(tmp_path, runner):
    bad = write_config(tmp_path / "bad.py", BAD)
    group = make_group()

    result = runner.invoke(group, ["--config", str(bad), "routes"])

    assert result.exit_code == 1
    assert result.exception is not None
    assert "config-boom-secret-xyz" in str(result.exception)


def test_cli_missing_config_file_is_usage_error(tmp_path, runner):
    group = make_group()

    result = runner.invoke(
        group, ["--config", str(tmp_path / "does-not-exist.py"), "config"]
    )

    assert result.exit_code == 2
    assert "does not exist" in result.output
    # All documented aliases are named in the parameter error.
    assert "--config" in result.output


def test_flask_config_env_var_is_not_consumed_as_config_option(
    tmp_path, runner, monkeypatch
):
    # ``FLASK_CONFIG`` is a common application-level convention; the new
    # option's automatic env name is ``FLASK_CONFIG_FILES`` so it must not
    # hijack ``FLASK_CONFIG``.
    monkeypatch.setenv("FLASK_CONFIG", str(tmp_path / "legacy-config.py"))
    group = make_group()

    result = runner.invoke(group, ["config"])

    assert result.exit_code == 0, result.output
    assert "legacy-config" not in result.output


def test_config_help_lists_new_surface(runner):
    group = make_group()

    result = runner.invoke(group, ["--help"])
    assert result.exit_code == 0
    assert "--config" in result.output
    assert "config" in result.output

    result = runner.invoke(group, ["config", "--help"])
    assert result.exit_code == 0
    assert "Show the resolved configuration" in result.output

    result = runner.invoke(group, ["config", "show", "--help"])
    assert result.exit_code == 0
    assert "Show the resolved configuration" in result.output


def test_existing_route_command_still_works_with_script_info(runner):
    app = Flask("uid1125")

    @app.route("/hello")
    def hello():
        return "hello"

    info = ScriptInfo(create_app=lambda: app)
    group = make_group(create_app=lambda: app)

    result = runner.invoke(group, ["routes"], obj=info)

    assert result.exit_code == 0, result.output
    assert "/hello" in result.output
    assert "hello" in result.output


# ---------------------------------------------------------------------------
# run_command lifecycle: no server on hard failure; reload error contract
# ---------------------------------------------------------------------------


def test_run_non_reloader_config_failure_never_starts_server(
    tmp_path, runner, monkeypatch
):
    bad = write_config(tmp_path / "bad.py", BAD)
    info = ScriptInfo(create_app=lambda: Flask("uid1125"), config_files=[bad])

    started = []

    def fake_run_simple(*args, **kwargs):
        started.append((args, kwargs))
        raise AssertionError("run_simple must not be called after load failure")

    monkeypatch.setattr("flask.cli.run_simple", fake_run_simple)
    monkeypatch.setattr("flask.cli.is_running_from_reloader", lambda: False)

    result = runner.invoke(global_cli, ["run"], obj=info)

    assert result.exit_code == 1
    assert result.exception is not None
    assert "config-boom-secret-xyz" in str(result.exception)
    assert started == []


def test_run_reloader_failure_installs_error_app_and_watches_config(
    tmp_path, runner, monkeypatch
):
    bad = write_config(tmp_path / "bad.py", BAD)
    info = ScriptInfo(create_app=lambda: Flask("uid1125"), config_files=[bad])
    captured = {}

    def fake_run_simple(host, port, app, **kwargs):
        captured["host"] = host
        captured["port"] = port
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.setattr("flask.cli.run_simple", fake_run_simple)
    monkeypatch.setattr("flask.cli.is_running_from_reloader", lambda: True)

    result = runner.invoke(global_cli, ["run"], obj=info)

    # The reloader-child path contains the failure instead of exiting and
    # hands the server an error WSGI app (the existing contract).
    assert result.exit_code == 0, result.output
    assert "app" in captured

    # Config sources are added to the reload watch set.
    assert str(bad) in captured["kwargs"]["extra_files"]

    # Subsequent requests handled by the fallback app report the original
    # error category/message rather than a half-configured application.
    def start_response(status, headers):
        return None

    with pytest.raises(RuntimeError, match="config-boom-secret-xyz"):
        captured["app"](
            {"REQUEST_METHOD": "GET", "PATH_INFO": "/", "wsgi.url_scheme": "http"},
            start_response,
        )


def test_run_forwards_config_files_and_extra_files_to_reloader(
    tmp_path, runner, monkeypatch
):
    cfg = write_config(tmp_path / "live.py", 'GREETING = "v1"\n')
    extra = write_config(tmp_path / "extra.txt", "watch me")
    info = ScriptInfo(create_app=lambda: Flask("uid1125"), config_files=[str(cfg)])
    captured = {}

    def fake_run_simple(host, port, app, **kwargs):
        captured["kwargs"] = kwargs
        captured["app"] = app

    monkeypatch.setattr("flask.cli.run_simple", fake_run_simple)
    monkeypatch.setattr("flask.cli.is_running_from_reloader", lambda: False)

    result = runner.invoke(
        global_cli,
        ["run", "--extra-files", str(extra), "--no-reload"],
        obj=info,
    )

    assert result.exit_code == 0, result.output
    extra_files = captured["kwargs"]["extra_files"]
    assert str(cfg) in extra_files
    assert str(extra) in extra_files
    # The real, fully loaded app is what the server would receive.
    assert isinstance(captured["app"], Flask)
    assert captured["app"].config["GREETING"] == "v1"


def test_repeated_cli_invocations_do_not_accumulate_state(tmp_path, runner):
    good = write_config(tmp_path / "good.py", GOOD_A)
    bad = write_config(tmp_path / "bad.py", BAD)
    group = make_group()

    for _ in range(2):
        failed = runner.invoke(group, ["--config", str(bad), "config"])
        assert failed.exit_code == 1

    ok = runner.invoke(group, ["--config", str(good), "config"])
    assert ok.exit_code == 0, ok.output
    assert "from-a" in ok.output
