"""Phased session cookie format migration (UID 1123).

The default signed-cookie session moves from the legacy unversioned
serialized dict to a versioned, tagged envelope (``{" sv": {"v": 1,
"d": ...}}``) while keeping both wire formats readable. The pipeline is
split into explicit phases:

* read/verify/identify (``SessionCookieCodec.read``);
* migrate/validate (``SessionCookieCodec.migrate``);
* serialize + round-trip validate + header gate + commit
  (``SessionCookieCodec.encode`` / ``verify`` and
  ``SecureCookieSessionInterface.save_session``).

Coverage:

* the new tagged envelope is emitted by default and preserves all tagged
  types (tuples, bytes, Markup, UUID, datetimes);
* legacy cookies are read and transparently upgraded to the tagged format;
* bad signatures, tampered/garbage tokens, expired cookies and unknown
  envelope versions degrade to an empty session instead of raising or
  partially migrating; unknown versions self-heal on the next write;
* cookie transport can be disabled (``SESSION_COOKIE_ENABLED=False`` or an
  empty ``SESSION_COOKIE_NAME``) and then nothing is persisted;
* failure messages and logs never contain the secret key or the raw cookie;
* the baseline commit flag is only set after serialization, validation and
  the response cookie commit succeed (fault injection for encode and commit);
* ``SESSION_COOKIE_FORMAT`` switches between ``auto``/``tagged`` and
  ``legacy`` per request, so rollback needs no restart and legacy wire
  behavior (including reading tagged cookies) keeps working;
* flash messages, permanent/expiry cookies, refresh-each-request,
  ``session_transaction``, custom ``SessionInterface`` implementations and
  subclasses overriding ``get_signing_serializer`` / ``get_cookie_name``
  stay compatible;
* old and new data and clients coexist in a parametrized read/write matrix.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import typing as t
import zlib
from datetime import datetime
from datetime import UTC
from uuid import uuid4

import pytest
from itsdangerous import URLSafeTimedSerializer
from itsdangerous.encoding import base64_encode
from itsdangerous.encoding import int_to_bytes
from itsdangerous.signer import Signer
from markupsafe import Markup

import flask
from flask.json.tag import TaggedJSONSerializer
from flask.sessions import _lazy_sha1
from flask.sessions import SecureCookieSessionInterface
from flask.sessions import SESSION_COOKIE_FORMAT_AUTO
from flask.sessions import SESSION_COOKIE_FORMAT_LEGACY
from flask.sessions import SESSION_COOKIE_FORMAT_TAGGED
from flask.sessions import SESSION_ENVELOPE_TAG_KEY
from flask.sessions import SESSION_ENVELOPE_VERSION
from flask.sessions import SessionCookieCodec
from flask.sessions import SessionCookieEncodeError
from flask.sessions import SessionCookieEnvelope
from flask.sessions import SessionCookieState
from flask.sessions import SessionInterface

# ---------------------------------------------------------------------------
# Wire-format helpers
# ---------------------------------------------------------------------------


def _signer_kwargs() -> dict:
    return {
        "key_derivation": "hmac",
        "digest_method": _lazy_sha1,
    }


def legacy_serializer(secret_key: str = "test key") -> URLSafeTimedSerializer:
    """A serializer exactly like the pre-migration default (no envelope tag)."""
    return URLSafeTimedSerializer(
        [secret_key],
        salt="cookie-session",
        serializer=TaggedJSONSerializer(),
        signer_kwargs=_signer_kwargs(),
    )


def interface_codec(app: flask.Flask) -> SessionCookieCodec:
    codec = app.session_interface.build_session_codec(app)
    assert codec is not None
    return codec


def make_legacy_cookie(app: flask.Flask, data: dict) -> str:
    """Build an old-format cookie value (bare signed tagged-JSON dict)."""
    return legacy_serializer(app.secret_key).dumps(dict(data))


def make_tagged_cookie(
    app: flask.Flask, data: dict, version: int = SESSION_ENVELOPE_VERSION
) -> str:
    """Build a new-format cookie, optionally with an unsupported version."""
    codec = interface_codec(app)
    if version == SESSION_ENVELOPE_VERSION:
        value, _ = codec.encode(data, SESSION_COOKIE_FORMAT_TAGGED)
        return value
    return codec.serializer.dumps(SessionCookieEnvelope(version, dict(data)))


def make_expired_cookie(app: flask.Flask, data: dict) -> str:
    """Build a legacy cookie whose timestamp is far in the past."""
    valid = make_legacy_cookie(app, data)
    payload_segment = valid.split(".", 1)[0]
    old_timestamp_segment = base64_encode(int_to_bytes(1_000_000_000)).decode()
    signer = Signer(
        app.secret_key,
        salt="cookie-session",
        **_signer_kwargs(),
    )
    signed = signer.sign(f"{payload_segment}.{old_timestamp_segment}".encode())
    return signed.decode()


def cookie_header(response: flask.Response, name: str = "session") -> str | None:
    for header in response.headers.getlist("Set-Cookie"):
        if header.split("=", 1)[0] == name:
            return header
    return None


def cookie_value(header: str) -> str:
    return header.split(";", 1)[0].split("=", 1)[1]


def decode_payload(value: str) -> dict:
    """Decode the outer payload segment of a cookie token.

    Itsdangerous' URL-safe mixin base64-encodes the inner serializer output
    and may zlib-compress it, marking the compressed segment with a leading
    ``.`` (so a compressed token splits into an empty first segment).
    """
    parts = value.split(".")
    if parts[0] == "":
        segment = parts[1]
        raw = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
        text = zlib.decompress(raw).decode("utf-8")
    else:
        segment = parts[0]
        text = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4)).decode(
            "utf-8"
        )
    return json.loads(text)


def load_cookie(app: flask.Flask, value: str) -> t.Any:
    """Verify and fully deserialize a cookie value through the real codec."""
    return interface_codec(app).serializer.loads(value)


def envelope_body(value: str) -> dict:
    payload = decode_payload(value)
    assert SESSION_ENVELOPE_TAG_KEY in payload
    body = payload[SESSION_ENVELOPE_TAG_KEY]
    assert isinstance(body, dict)
    return body


def envelope_version(value: str) -> int:
    return envelope_body(value)["v"]


def envelope_data(value: str) -> dict:
    # JSON-level data (still carrying tag structures for special types);
    # use load_cookie() for fully untagged Python values.
    return envelope_body(value)["d"]


def loaded_envelope(app: flask.Flask, value: str) -> SessionCookieEnvelope:
    payload = load_cookie(app, value)
    assert isinstance(payload, SessionCookieEnvelope)
    return payload


def is_tagged_envelope(value: str) -> bool:
    return SESSION_ENVELOPE_TAG_KEY in decode_payload(value)


@pytest.fixture
def session_app(app: flask.Flask) -> flask.Flask:
    """App with routes that expose and mutate the session."""

    @app.get("/echo")
    def echo() -> flask.Response:
        return flask.jsonify(dict(flask.session))

    @app.get("/set")
    def set_route() -> str:
        flask.session["value"] = 42
        flask.session["name"] = "ada"
        return "set"

    @app.get("/bump")
    def bump() -> str:
        flask.session["n"] = flask.session.get("n", 0) + 1
        return str(flask.session["n"])

    @app.get("/flash")
    def flash_route() -> str:
        flask.flash("hello-migration")
        flask.flash(Markup("<em>safe</em>"), "warning")
        return "flashed"

    @app.get("/flashes")
    def flashes() -> flask.Response:
        return flask.jsonify(flask.get_flashed_messages(with_categories=True))

    @app.get("/permanent")
    def permanent_route() -> str:
        flask.session["keep"] = True
        flask.session.permanent = True
        return "permanent"

    @app.get("/special-set")
    def special_set() -> str:
        flask.session["t"] = SPECIAL_TUPLE
        flask.session["b"] = SPECIAL_BYTES
        flask.session["m"] = SPECIAL_MARKUP
        flask.session["u"] = SPECIAL_UUID
        flask.session["d"] = SPECIAL_DATETIME
        return "special-set"

    @app.get("/special-get")
    def special_get() -> flask.Response:
        s = flask.session
        return flask.jsonify(
            {
                "t": list(s["t"]),
                "b64": base64.b64encode(s["b"]).decode("ascii"),
                "m": str(s["m"]),
                "u": str(s["u"]),
                "d": s["d"].isoformat(),
            }
        )

    return app


SPECIAL_DATETIME = datetime.now(UTC).replace(microsecond=0)
SPECIAL_UUID = uuid4()
SPECIAL_TUPLE = (1, 2, 3)
SPECIAL_BYTES = b"\xff\x00"
SPECIAL_MARKUP = Markup("<html>")


# ---------------------------------------------------------------------------
# Phase unit tests for the codec
# ---------------------------------------------------------------------------


def test_codec_read_empty_and_absent(app):
    codec = interface_codec(app)
    assert codec.read(None, 3600).status == "empty"
    assert codec.read("", 3600).status == "empty"


def test_codec_read_legacy_and_tagged(app):
    codec = interface_codec(app)
    data = {"a": 1, "t": (1, 2), "b": b"\xff"}

    legacy = make_legacy_cookie(app, data)
    read_legacy = codec.read(legacy, 3600)
    assert read_legacy.ok
    assert read_legacy.format == SESSION_COOKIE_FORMAT_LEGACY
    assert read_legacy.version is None
    assert read_legacy.data["t"] == (1, 2)
    assert type(read_legacy.data["b"]) is bytes

    tagged = make_tagged_cookie(app, data)
    read_tagged = codec.read(tagged, 3600)
    assert read_tagged.ok
    assert read_tagged.format == SESSION_COOKIE_FORMAT_TAGGED
    assert read_tagged.version == SESSION_ENVELOPE_VERSION
    assert read_tagged.data == data


def test_codec_unknown_version_degrades(app):
    codec = interface_codec(app)
    value = make_tagged_cookie(app, {"secret": "x"}, version=99)
    read = codec.read(value, 3600)
    assert read.status == "degraded"
    assert read.reason == "unknown_version"
    assert read.version == 99
    assert read.data == {}
    # The safe message must not embed the version payload's data.
    assert "secret" not in read.message


def test_codec_bad_signature_tamper_and_garbage(app):
    codec = interface_codec(app)
    valid = make_tagged_cookie(app, {"a": 1})
    parts = valid.split(".")

    # Corrupt the signature segment while keeping the token shape.
    tampered_signature = ".".join([parts[0], parts[1], "A" * len(parts[2])])
    tampered_payload = ".".join([parts[0][:-2] + "AA", parts[1], parts[2]])

    for value, reason in (
        (tampered_signature, "bad_signature"),
        (tampered_payload, "bad_signature"),
        ("completely-not-a-token", "bad_signature"),
    ):
        read = codec.read(value, 3600)
        assert read.status == "degraded"
        assert read.reason == reason


def test_codec_expired_degrades(app):
    codec = interface_codec(app)
    expired = make_expired_cookie(app, {"old": True})
    read = codec.read(expired, max_age=31 * 24 * 3600)
    assert read.status == "degraded"
    assert read.reason == "expired"


def test_codec_migrate_returns_owned_plain_dict(app):
    codec = interface_codec(app)
    read = codec.read(make_legacy_cookie(app, {"a": [1, 2]}), 3600)
    migrated = codec.migrate(read)
    assert migrated == {"a": [1, 2]}
    # The migrated mapping is an owned top-level copy: rebinding or adding
    # keys does not touch the decoded read result. Nested mutable values keep
    # the usual shallow-copy semantics of dict/session construction.
    migrated["a"] = [9]
    migrated["new"] = 1
    assert read.data == {"a": [1, 2]}


def test_codec_encode_formats_and_verify(app):
    codec = interface_codec(app)
    data = {"a": 1}

    legacy_value, legacy_version = codec.encode(data, SESSION_COOKIE_FORMAT_LEGACY)
    assert legacy_version is None
    assert not is_tagged_envelope(legacy_value)
    codec.verify(legacy_value, SESSION_COOKIE_FORMAT_LEGACY)
    assert codec.read(legacy_value, 3600).format == SESSION_COOKIE_FORMAT_LEGACY

    tagged_value, tagged_version = codec.encode(data, SESSION_COOKIE_FORMAT_TAGGED)
    assert tagged_version == SESSION_ENVELOPE_VERSION
    assert is_tagged_envelope(tagged_value)
    assert envelope_version(tagged_value) == SESSION_ENVELOPE_VERSION
    assert envelope_data(tagged_value) == data
    codec.verify(tagged_value, SESSION_COOKIE_FORMAT_TAGGED)
    assert codec.read(tagged_value, 3600).format == SESSION_COOKIE_FORMAT_TAGGED


def test_codec_verify_rejects_tampered_value(app):
    codec = interface_codec(app)
    value, _ = codec.encode({"a": 1}, SESSION_COOKIE_FORMAT_TAGGED)
    parts = value.split(".")
    tampered = ".".join([parts[0], parts[1], "A" * len(parts[2])])
    with pytest.raises(SessionCookieEncodeError):
        codec.verify(tampered, SESSION_COOKIE_FORMAT_TAGGED)


def test_codec_unknown_format_rejected(app):
    codec = interface_codec(app)
    with pytest.raises(Exception, match="Unknown session cookie format"):
        codec.encode({"a": 1}, "v99")


def test_new_config_defaults(app):
    assert app.config["SESSION_COOKIE_FORMAT"] == SESSION_COOKIE_FORMAT_AUTO
    assert app.config["SESSION_COOKIE_ENABLED"] is True
    interface = app.session_interface
    assert interface.get_cookie_format(app) == SESSION_COOKIE_FORMAT_AUTO
    assert interface.get_write_format(app) == SESSION_COOKIE_FORMAT_TAGGED
    assert interface.is_cookie_enabled(app) is True


def test_read_session_cookie_phase_entry_point(app):
    interface = app.session_interface
    legacy = make_legacy_cookie(app, {"phase": "read"})
    with app.test_request_context("/", headers={"Cookie": f"session={legacy}"}) as ctx:
        read = interface.read_session_cookie(app, ctx.request)
    assert read.ok
    assert read.format == SESSION_COOKIE_FORMAT_LEGACY
    assert read.data == {"phase": "read"}


# ---------------------------------------------------------------------------
# End-to-end migration and compatibility over HTTP
# ---------------------------------------------------------------------------


def test_default_write_uses_tagged_envelope(session_app, client):
    response = client.get("/set")
    assert response.status_code == 200
    header = cookie_header(response)
    assert header is not None
    value = cookie_value(header)
    assert is_tagged_envelope(value)
    assert envelope_version(value) == SESSION_ENVELOPE_VERSION
    assert envelope_data(value) == {"value": 42, "name": "ada"}
    # The cookie attributes and security flags are unchanged.
    lowered = header.lower()
    assert "httponly" in lowered
    assert "path=/" in lowered


def test_tagged_cookie_round_trips_special_types(session_app, client, app):
    set_response = client.get("/special-set")
    assert set_response.status_code == 200

    # The emitted envelope carries the fully tagged Python values.
    value = cookie_value(cookie_header(set_response))
    envelope = loaded_envelope(app, value)
    assert envelope.version == SESSION_ENVELOPE_VERSION
    assert envelope.data["t"] == SPECIAL_TUPLE
    assert type(envelope.data["b"]) is bytes
    assert envelope.data["b"] == SPECIAL_BYTES
    assert isinstance(envelope.data["m"], Markup)
    assert envelope.data["m"] == SPECIAL_MARKUP
    assert envelope.data["u"] == SPECIAL_UUID
    assert envelope.data["d"] == SPECIAL_DATETIME

    # A second request reads the cookie back and the values survive.
    response = client.get("/special-get")
    assert response.status_code == 200
    body = response.get_json()
    assert body["t"] == [1, 2, 3]
    assert base64.b64decode(body["b64"]) == SPECIAL_BYTES
    assert body["m"] == "<html>"
    assert body["u"] == str(SPECIAL_UUID)
    assert datetime.fromisoformat(body["d"]) == SPECIAL_DATETIME


def test_legacy_cookie_is_read_and_upgraded(session_app, client, app):
    legacy = make_legacy_cookie(app, {"value": 7, "name": "legacy"})
    client.set_cookie("session", legacy, domain="localhost")

    echo = client.get("/echo")
    assert echo.status_code == 200
    assert echo.get_json() == {"value": 7, "name": "legacy"}

    # A mutating request migrates the browser value to the tagged format.
    upgraded = client.get("/bump")
    assert upgraded.data == b"1"
    header = cookie_header(upgraded)
    assert header is not None
    value = cookie_value(header)
    assert is_tagged_envelope(value)
    assert loaded_envelope(app, value).data == {
        "value": 7,
        "name": "legacy",
        "n": 1,
    }

    # The upgraded cookie is readable on the next request.
    assert client.get("/echo").get_json() == {
        "value": 7,
        "name": "legacy",
        "n": 1,
    }


def test_legacy_cookie_with_special_types_migrates_losslessly(app, client):
    now = datetime.now(UTC).replace(microsecond=0)
    legacy_data = {"t": (1, 2), "b": b"\x00\xff", "m": Markup("<b>x</b>"), "d": now}
    legacy = make_legacy_cookie(app, legacy_data)

    @app.get("/types")
    def types() -> flask.Response:
        s = flask.session
        return flask.jsonify(
            {
                "tuple": list(s["t"]),
                "bytes": base64.b64encode(s["b"]).decode(),
                "markup": str(s["m"]),
                "date": s["d"].isoformat(),
            }
        )

    @app.get("/write-types")
    def write_types() -> str:
        flask.session["migrated"] = True
        return "ok"

    client.set_cookie("session", legacy, domain="localhost")

    response = client.get("/types")
    assert response.status_code == 200
    assert response.get_json() == {
        "tuple": [1, 2],
        "bytes": base64.b64encode(b"\x00\xff").decode(),
        "markup": "<b>x</b>",
        "date": now.isoformat(),
    }

    # The mutating request upgrades the legacy cookie to the tagged envelope
    # while carrying every special-typed value across the migration.
    written = client.get("/write-types")
    assert written.status_code == 200
    value = cookie_value(cookie_header(written))
    migrated = loaded_envelope(app, value).data
    assert migrated["migrated"] is True
    assert migrated["t"] == (1, 2)
    assert migrated["b"] == b"\x00\xff"
    assert isinstance(migrated["m"], Markup)
    assert migrated["m"] == Markup("<b>x</b>")
    assert migrated["d"] == now

    # The upgraded cookie reads back through a fresh request.
    again = client.get("/types")
    assert again.get_json()["tuple"] == [1, 2]
    assert base64.b64decode(again.get_json()["bytes"]) == b"\x00\xff"
    assert again.get_json()["markup"] == "<b>x</b>"


def test_unknown_version_becomes_empty_and_self_heals(session_app, client, app):
    bad = make_tagged_cookie(app, {"user": "should-not-survive"}, version=99)
    client.set_cookie("session", bad, domain="localhost")

    echo = client.get("/echo")
    assert echo.status_code == 200
    assert echo.get_json() == {}

    # The next mutating request writes a valid tagged cookie, replacing the
    # unsupported one and restoring consistency.
    healed = client.get("/set")
    assert healed.status_code == 200
    value = cookie_value(cookie_header(healed))
    assert envelope_version(value) == SESSION_ENVELOPE_VERSION

    assert client.get("/echo").get_json() == {"value": 42, "name": "ada"}


def test_bad_signature_and_garbage_become_empty(session_app, client, app, caplog):
    with caplog.at_level(logging.DEBUG, logger="flask.sessions"):
        tampered = make_tagged_cookie(app, {"a": 1})
        client.set_cookie("session", tampered[:-5] + "zzzzz", domain="localhost")
        assert client.get("/echo").get_json() == {}

        client.set_cookie("session", "not-a-valid-cookie-value", domain="localhost")
        assert client.get("/echo").get_json() == {}

    session_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == "flask.sessions"
    ]
    assert any("bad_signature" in message for message in session_logs)
    # Logs carry reason codes only: no raw cookie or secret material.
    assert "test key" not in "\n".join(session_logs)
    assert "not-a-valid-cookie-value" not in "\n".join(session_logs)


def test_expired_cookie_becomes_empty(session_app, client, app):
    expired = make_expired_cookie(app, {"login": "old"})
    client.set_cookie("session", expired, domain="localhost")
    response = client.get("/echo")
    assert response.status_code == 200
    assert response.get_json() == {}


def test_flash_survives_tagged_migration(session_app, client):
    first = client.get("/flash")
    assert first.status_code == 200
    assert is_tagged_envelope(cookie_value(cookie_header(first)))

    messages = client.get("/flashes")
    assert messages.status_code == 200
    assert messages.get_json() == [
        ["message", "hello-migration"],
        ["warning", "<em>safe</em>"],
    ]

    # Flash messages are consumed; the next read is empty and no error.
    assert client.get("/flashes").get_json() == []


def test_permanent_cookie_expiry_and_permanent_flag(session_app, client, app):
    response = client.get("/permanent")
    header = cookie_header(response)
    assert header is not None
    assert re.search(r"(?i)\bexpires=", header)

    body = loaded_envelope(app, cookie_value(header)).data
    assert body["_permanent"] is True
    assert body["keep"] is True

    # The permanent flag and data are visible on the next request.
    echo = client.get("/echo")
    assert echo.get_json() == {"keep": True, "_permanent": True}
    next_header = cookie_header(echo)
    # SESSION_REFRESH_EACH_REQUEST defaults to True and permanent sessions
    # are refreshed, so another Expires header is emitted.
    assert next_header is not None
    assert re.search(r"(?i)\bexpires=", next_header)


def test_refresh_each_request_false_keeps_non_modified_cookie(session_app, app, client):
    app.config["SESSION_REFRESH_EACH_REQUEST"] = False
    client.get("/permanent")
    # A subsequent read-only request must not resend the cookie.
    echo = client.get("/echo")
    assert cookie_header(echo) is None


def test_session_transaction_uses_phased_pipeline(session_app, client):
    with client.session_transaction() as sess:
        sess["tx"] = "value"
        sess["tuple"] = (1, 2)

    echo = client.get("/echo")
    data = echo.get_json()
    assert data["tx"] == "value"
    # JSON transports the tagged tuple as a JSON array; the cookie itself
    # preserves the tuple type.
    assert data["tuple"] == [1, 2]


# ---------------------------------------------------------------------------
# Disabling the cookie transport
# ---------------------------------------------------------------------------


def test_disabled_cookie_config_persists_nothing(session_app, client):
    session_app.config["SESSION_COOKIE_ENABLED"] = False

    response = client.get("/set")
    assert response.status_code == 200
    assert cookie_header(response) is None

    # The data never reached the browser, so a follow-up request is empty.
    assert client.get("/echo").get_json() == {}


def test_disabled_cookie_empty_name_persists_nothing(app, client):
    app.config["SESSION_COOKIE_NAME"] = ""

    @app.get("/set")
    def set_route() -> str:
        flask.session["x"] = 1
        return "ok"

    response = client.get("/set")
    assert cookie_header(response, name="") is None
    assert "set-cookie" not in response.headers


def test_disabled_transport_open_state_and_save_noop(app):
    app.config["SESSION_COOKIE_ENABLED"] = False
    interface = app.session_interface

    with app.test_request_context("/") as ctx:
        sess = interface.open_session(app, ctx.request)
        assert isinstance(sess, flask.sessions.SecureCookieSession)
        assert sess._cookie_state.transport_enabled is False

        sess["x"] = 1
        response = app.response_class()
        interface.save_session(app, sess, response)
        assert response.headers.getlist("Set-Cookie") == []
        assert sess._cookie_state.committed is False


# ---------------------------------------------------------------------------
# Write-phase ordering and failure containment
# ---------------------------------------------------------------------------


def test_serialization_failure_is_safe_and_does_not_commit(app):
    interface = app.session_interface

    class Unserializable:
        pass

    with app.test_request_context("/") as ctx:
        sess = interface.open_session(app, ctx.request)
        sess["bad"] = Unserializable()
        response = app.response_class()

        with pytest.raises(SessionCookieEncodeError) as exc_info:
            interface.save_session(app, sess, response)

        message = str(exc_info.value)
        assert "test key" not in message
        assert "Unserializable" not in message
        assert response.headers.getlist("Set-Cookie") == []
        # Baseline must not be marked committed after a failed serialization.
        assert sess._cookie_state.committed is False


def test_commit_failure_does_not_replace_baseline(app, monkeypatch):
    interface = app.session_interface

    with app.test_request_context("/") as ctx:
        sess = interface.open_session(app, ctx.request)
        sess["ok"] = True
        response = app.response_class()

        def failing_set_cookie(*args, **kwargs):
            raise OSError("response headers are already committed")

        monkeypatch.setattr(response, "set_cookie", failing_set_cookie)

        with pytest.raises(OSError, match="already committed"):
            interface.save_session(app, sess, response)

        assert response.headers.getlist("Set-Cookie") == []
        assert sess._cookie_state.committed is False
        assert sess._cookie_state.write_format is None


def test_header_gate_rejects_response_without_headers(app):
    interface = app.session_interface
    sess = interface.session_class({"a": 1})
    sess["b"] = 2  # mark modified so save reaches the write phase
    state = SessionCookieState()
    sess._cookie_state = state

    class FakeResponse:
        headers = None

    with pytest.raises(flask.sessions.SessionCookieCommitError):
        interface.save_session(app, sess, FakeResponse())  # type: ignore[arg-type]

    assert state.committed is False


def test_safe_degradation_messages_have_no_material():
    read = flask.sessions.SessionCookieRead.degraded("unknown_version", version=99)
    assert read.message
    for secret_like in ("secret", "key", "signature", "session="):
        assert secret_like not in read.message.lower()


# ---------------------------------------------------------------------------
# Format selection, coexistence and runtime rollback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "write_mode",
    [
        SESSION_COOKIE_FORMAT_AUTO,
        SESSION_COOKIE_FORMAT_TAGGED,
        SESSION_COOKIE_FORMAT_LEGACY,
    ],
)
@pytest.mark.parametrize(
    "seed_format",
    [
        SESSION_COOKIE_FORMAT_LEGACY,
        SESSION_COOKIE_FORMAT_TAGGED,
    ],
)
def test_format_coexistence_matrix(session_app, client, app, write_mode, seed_format):
    session_app.config["SESSION_COOKIE_FORMAT"] = write_mode
    data = {"name": "ada", "n": 3}

    if seed_format == SESSION_COOKIE_FORMAT_LEGACY:
        seed = make_legacy_cookie(app, data)
    else:
        seed = make_tagged_cookie(app, data)
    client.set_cookie("session", seed, domain="localhost")

    # The reader accepts both formats regardless of the write mode.
    assert client.get("/echo").get_json() == data

    written = client.get("/set")
    value = cookie_value(cookie_header(written))
    merged = {**data, "value": 42, "name": "ada"}

    if write_mode == SESSION_COOKIE_FORMAT_LEGACY:
        assert not is_tagged_envelope(value)
        assert decode_payload(value) == merged
    else:
        assert is_tagged_envelope(value)
        assert envelope_version(value) == SESSION_ENVELOPE_VERSION
        assert envelope_data(value) == merged

    assert client.get("/echo").get_json() == merged


def test_runtime_rollback_to_legacy_and_back_without_restart(session_app, client, app):
    # Default auto mode migrates to tagged.
    first = client.get("/set")
    tagged = cookie_value(cookie_header(first))
    assert is_tagged_envelope(tagged)

    # Roll back to the legacy wire format at runtime (config is read per
    # request; no process restart or module reload).
    session_app.config["SESSION_COOKIE_FORMAT"] = SESSION_COOKIE_FORMAT_LEGACY
    rolled_back = client.get("/set")
    legacy = cookie_value(cookie_header(rolled_back))
    assert not is_tagged_envelope(legacy)

    # The old public wire format is exactly what the legacy serializer reads.
    decoded = legacy_serializer(app.secret_key).loads(legacy, max_age=3600)
    assert decoded == {"value": 42, "name": "ada"}

    # The legacy cookie works through the test client.
    assert client.get("/echo").get_json() == {"value": 42, "name": "ada"}

    # Switch forward again to tagged, still in the same process/client.
    session_app.config["SESSION_COOKIE_FORMAT"] = SESSION_COOKIE_FORMAT_TAGGED
    forward = client.get("/set")
    assert is_tagged_envelope(cookie_value(cookie_header(forward)))
    assert client.get("/echo").get_json() == {"value": 42, "name": "ada"}


def test_legacy_write_mode_still_reads_tagged_cookie(session_app, client, app):
    session_app.config["SESSION_COOKIE_FORMAT"] = SESSION_COOKIE_FORMAT_LEGACY
    tagged = make_tagged_cookie(app, {"from": "new-format"})
    client.set_cookie("session", tagged, domain="localhost")

    assert client.get("/echo").get_json() == {"from": "new-format"}

    response = client.get("/bump")
    # /bump adds n; the written cookie is legacy because of the rollback mode.
    value = cookie_value(cookie_header(response))
    assert not is_tagged_envelope(value)
    assert legacy_serializer(app.secret_key).loads(value, max_age=3600) == {
        "from": "new-format",
        "n": 1,
    }


def test_invalid_format_config_raises_safe_value_error(session_app, client):
    session_app.config["SESSION_COOKIE_FORMAT"] = "mystery-format"
    with pytest.raises(ValueError, match="SESSION_COOKIE_FORMAT"):
        client.get("/set")


def test_format_aliases_are_accepted(session_app, client):
    for alias, expected_tagged in (
        ("v2", True),
        ("new", True),
        ("legacy", False),
        ("v1", False),
        ("AUTO", True),
        ("tagged-v2", True),
    ):
        session_app.config["SESSION_COOKIE_FORMAT"] = alias
        response = client.get("/bump")
        value = cookie_value(cookie_header(response))
        assert is_tagged_envelope(value) is expected_tagged


# ---------------------------------------------------------------------------
# Custom SessionInterface / subclass compatibility
# ---------------------------------------------------------------------------


def test_custom_session_interface_contract_still_works(app, client):
    calls = {"open": 0, "save": 0}

    class RecordingSessionInterface(SessionInterface):
        def open_session(self, app, request):
            calls["open"] += 1
            # Return a standard secure-cookie session owned by the default
            # class but do not use the migration pipeline.
            return flask.sessions.SecureCookieSession({"custom": True})

        def save_session(self, app, session, response):
            calls["save"] += 1
            response.set_cookie("custom-session", "yes", httponly=True)

    app.session_interface = RecordingSessionInterface()

    @app.get("/custom")
    def custom() -> str:
        return "custom"

    response = client.get("/custom")
    assert response.status_code == 200
    assert calls == {"open": 1, "save": 1}
    assert cookie_header(response, name="custom-session") is not None


def test_subclass_overriding_signing_serializer_keeps_pipeline(app, client):
    class CustomSerializerInterface(SecureCookieSessionInterface):
        def __init__(self) -> None:
            self.serializer_calls = 0

        def get_signing_serializer(self, app):
            self.serializer_calls += 1
            return super().get_signing_serializer(app)

    interface = CustomSerializerInterface()
    app.session_interface = interface

    @app.get("/x")
    def x() -> flask.Response:
        flask.session["k"] = "v"
        return flask.jsonify(dict(flask.session))

    response = client.get("/x")
    assert response.status_code == 200
    assert response.get_json() == {"k": "v"}
    assert interface.serializer_calls >= 1
    # The subclass hook is still the single signing integration point and the
    # new tagged format is produced through it.
    assert is_tagged_envelope(cookie_value(cookie_header(response)))

    assert client.get("/x").get_json() == {"k": "v"}


def test_dynamic_cookie_name_subclass_still_migrates(app, client):
    class DynamicNameInterface(SecureCookieSessionInterface):
        def get_cookie_name(self, app):
            if flask.request.path.endswith("dynamic"):
                return "dynamic_session"
            return super().get_cookie_name(app)

    app.session_interface = DynamicNameInterface()

    @app.get("/dynamic")
    def dynamic() -> str:
        flask.session["d"] = 1
        return "dynamic"

    response = client.get("/dynamic")
    header = cookie_header(response, name="dynamic_session")
    assert header is not None
    assert is_tagged_envelope(cookie_value(header))

    # The default cookie name is not used on this route.
    assert cookie_header(response, name="session") is None
