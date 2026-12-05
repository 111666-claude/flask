"""Regression and capability tests for UID 1124.

Covers the diagnostic error-response pipeline:

* an error's category, public message and diagnostic id are pinned once
  before a representation is chosen;
* ``BusinessError`` is rendered as JSON or HTML according to ``Accept``,
  using the application's JSON provider, with a correlatable id in the body
  and ``X-Diagnostic-Id`` header;
* internal exception text and tracebacks stay in the server log only;
* a failing custom error handler is contained: the same handler is not
  re-entered, the failure is logged once per episode, and the built-in safe
  diagnostic response is returned;
* existing handler precedence, string/dict success responses, JSON provider,
  ``after_request``/teardown, blueprint and debug/propagation behavior stay
  compatible;
* cancellation (``BaseException``) is not converted into an error response,
  and repeated/duplicate submissions produce correlated but distinct
  outcomes without polluting later requests.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from contextlib import contextmanager

import pytest
from werkzeug.exceptions import InternalServerError
from werkzeug.exceptions import NotFound
from werkzeug.test import EnvironBuilder

import flask
from flask import BusinessError
from flask import ErrorDiagnostic
from flask.errors import classify_error
from flask.errors import DIAGNOSTIC_ID_HEADER
from flask.errors import negotiate_error_representation
from flask.errors import new_diagnostic_id
from flask.errors import normalize_diagnostic_id
from flask.errors import pin_diagnostic
from flask.globals import app_ctx

_DIAGNOSTIC_ID_RE = re.compile(r"^flask-[0-9a-f]{32}$")


class _RecordHandler(logging.Handler):
    """Collects log records so tests can assert exact logging behavior."""

    def __init__(self) -> None:
        super().__init__(level=logging.NOTSET)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def text(self) -> str:
        formatter = logging.Formatter("%(levelname)s %(name)s: %(message)s")
        return "\n".join(formatter.format(record) for record in self.records)


@contextmanager
def capture_logs(logger_name: str = "flask_test", level: int = logging.DEBUG):
    logger = logging.getLogger(logger_name)
    handler = _RecordHandler()
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(level)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


@pytest.fixture
def diag_app(app):
    """An app with the standard business-error route and a success route."""
    app.testing = False

    @app.route("/biz")
    def business_failure():
        raise BusinessError(
            "库存不足",
            category="inventory_unavailable",
            status_code=409,
            details={"sku": "A1", "warehouse": "SH"},
        )

    @app.route("/ok")
    def success():
        return {"status": "ok"}

    return app


# ---------------------------------------------------------------------------
# Pure building blocks: pinning, ids, negotiation and rendering
# ---------------------------------------------------------------------------


def test_diagnostic_ids_are_unique_and_safe():
    first = new_diagnostic_id()
    second = new_diagnostic_id()
    assert _DIAGNOSTIC_ID_RE.fullmatch(first)
    assert first != second

    assert normalize_diagnostic_id("idem-key_123.X") == "idem-key_123.X"
    assert normalize_diagnostic_id("flask-0123456789abcdef") == (
        "flask-0123456789abcdef"
    )

    for bad in (
        "",
        "a b",
        "a\nb",
        "a/b",
        "a;b",
        "x" * 65,
        None,
        123,
    ):
        assert normalize_diagnostic_id(bad) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("accept", "expected"),
    [
        (None, "json"),
        ("", "json"),
        ("application/json", "json"),
        ("application/problem+json", "json"),
        ("application/vnd.api+json", "json"),
        ("application/json; charset=utf-8", "json"),
        ("text/html", "html"),
        ("application/xhtml+xml", "html"),
        (
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "html",
        ),
        ("application/json;q=0.9, text/html;q=0.8", "json"),
        ("text/html;q=0.1, application/json;q=0.9", "json"),
        ("application/json, text/html;q=0.9", "json"),
        ("text/html;q=0.9, application/json", "json"),
        ("*/*", "json"),
        ("application/json, text/html", "json"),
        ("text/html, application/json", "html"),
        ("image/png", "json"),
        ("application/json;q=0.0, text/html", "html"),
    ],
)
def test_negotiate_error_representation(accept, expected):
    assert negotiate_error_representation(accept) == expected


def test_error_diagnostic_is_frozen_and_renders_safe_html():
    diagnostic = ErrorDiagnostic(
        category="business_error",
        message="<script>alert(1)</script>",
        diagnostic_id="flask-abc123",
        status_code=400,
        details={"query": "<b>q</b>"},
    )

    payload = diagnostic.to_payload()
    assert payload == {
        "category": "business_error",
        "message": "<script>alert(1)</script>",
        "diagnostic_id": "flask-abc123",
        "status_code": 400,
        "details": {"query": "<b>q</b>"},
    }

    html = diagnostic.to_html()
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;b&gt;q&lt;/b&gt;" in html
    assert 'id="diagnostic-id"' in html
    assert 'data-diagnostic-id="flask-abc123"' in html
    assert "flask-abc123" in html
    assert "Bad Request" in html

    assert diagnostic.to_plain_text().startswith("Bad Request (400)")

    with pytest.raises(dataclasses.FrozenInstanceError):
        diagnostic.category = "other"  # type: ignore[misc]


def test_classify_error_pins_safe_public_messages():
    business = BusinessError(
        "公开消息",
        category="category_x",
        status_code=409,
        details={"k": "v"},
        diagnostic_id="corr-1",
    )
    pinned = classify_error(business)
    assert pinned.diagnostic_id == "corr-1"
    assert pinned.category == "category_x"
    assert pinned.message == "公开消息"
    assert pinned.status_code == 409
    assert pinned.details == {"k": "v"}

    # An unsafe caller-supplied override is ignored; with no id on the
    # exception itself a fresh generated id is used.
    plain_business = BusinessError("plain")
    replaced = classify_error(plain_business, diagnostic_id="bad id!!")
    assert _DIAGNOSTIC_ID_RE.fullmatch(replaced.diagnostic_id)

    # A valid override wins over a generated id.
    overridden = classify_error(plain_business, diagnostic_id="over-ridden-1")
    assert overridden.diagnostic_id == "over-ridden-1"

    # Unexpected internal exceptions never contribute their text publicly.
    internal = RuntimeError("SECRET database password")
    internal_diagnostic = classify_error(internal)
    assert internal_diagnostic.category == "internal_error"
    assert internal_diagnostic.status_code == 500
    assert "SECRET" not in internal_diagnostic.message
    assert internal_diagnostic.message == "The server encountered an unexpected error."

    # 4xx HTTP errors keep their intended-public description.
    not_found = NotFound("具体的资源描述")
    not_found_diagnostic = classify_error(not_found)
    assert not_found_diagnostic.status_code == 404
    assert not_found_diagnostic.category == "http_404"
    assert not_found_diagnostic.message == "具体的资源描述"

    # 5xx HTTP errors collapse to the generic safe message.
    server_error = InternalServerError("SECRET stack detail")
    server_diagnostic = classify_error(server_error)
    assert server_diagnostic.status_code == 500
    assert "SECRET" not in server_diagnostic.message


def test_pin_diagnostic_is_stable_for_one_exception():
    exc = RuntimeError("same failure")
    first = pin_diagnostic(exc)
    second = pin_diagnostic(exc)
    assert first is second
    assert exc._flask_error_diagnostic is first


# ---------------------------------------------------------------------------
# Accept-driven JSON / HTML business error responses
# ---------------------------------------------------------------------------


def test_business_error_returns_json_for_json_accept(diag_app, client):
    response = client.get("/biz", headers={"Accept": "application/json"})

    assert response.status_code == 409
    assert response.mimetype == "application/json"

    data = response.get_json()
    assert data["category"] == "inventory_unavailable"
    assert data["message"] == "库存不足"
    assert data["status_code"] == 409
    assert data["details"] == {"sku": "A1", "warehouse": "SH"}

    diagnostic_id = data["diagnostic_id"]
    assert _DIAGNOSTIC_ID_RE.fullmatch(diagnostic_id)
    assert response.headers[DIAGNOSTIC_ID_HEADER] == diagnostic_id
    assert "Accept" in response.headers["Vary"]


def test_business_error_returns_html_for_html_accept(diag_app, client):
    response = client.get("/biz", headers={"Accept": "text/html"})

    assert response.status_code == 409
    assert response.mimetype == "text/html"

    body = response.data.decode("utf-8")
    diagnostic_id = response.headers[DIAGNOSTIC_ID_HEADER]
    assert diagnostic_id in body
    assert 'id="diagnostic-id"' in body
    assert "库存不足" in body
    assert "Conflict" in body  # standard reason phrase for 409
    assert "inventory_unavailable" in body


def test_business_error_defaults_to_json_without_accept(diag_app, client):
    response = client.get("/biz")
    assert response.status_code == 409
    assert response.mimetype == "application/json"
    assert response.get_json()["diagnostic_id"]


@pytest.mark.parametrize(
    ("accept", "kind"),
    [
        ("application/json", "json"),
        ("application/problem+json", "json"),
        ("application/vnd.api+json", "json"),
        ("text/html", "html"),
        ("text/html,application/json;q=0.9", "html"),
        ("application/json;q=0.9,text/html;q=0.8", "json"),
        ("*/*", "json"),
    ],
)
def test_accept_negotiation_end_to_end(diag_app, client, accept, kind):
    response = client.get("/biz", headers={"Accept": accept})
    assert response.status_code == 409
    if kind == "json":
        assert response.mimetype == "application/json"
        assert response.get_json()["category"] == "inventory_unavailable"
    else:
        assert response.mimetype == "text/html"
        assert "inventory_unavailable" in response.data.decode()


def test_business_error_html_escapes_markup_and_json_keeps_text(app, client):
    app.testing = False

    @app.route("/x")
    def markup_error():
        raise BusinessError(
            "<script>alert(1)</script>",
            category="xss_demo",
            status_code=400,
            details={"note": "<img src=x onerror=alert(1)>"},
        )

    html_response = client.get("/x", headers={"Accept": "text/html"})
    html_body = html_response.data.decode("utf-8")
    assert "<script>alert(1)</script>" not in html_body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_body
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_body

    json_response = client.get("/x", headers={"Accept": "application/json"})
    assert json_response.mimetype == "application/json"
    assert json_response.get_json()["message"] == "<script>alert(1)</script>"


def test_business_error_logs_diagnostic_but_never_leaks_cause(app, client):
    app.testing = False
    secret = "SECRET_INTERNAL_TOKEN_9f8e7d"

    @app.route("/chain")
    def chained():
        try:
            raise RuntimeError(secret)
        except RuntimeError as cause:
            raise BusinessError(
                "操作失败，请稍后重试",
                category="upstream_failure",
                status_code=502,
            ) from cause

    with capture_logs() as logs:
        response = client.get("/chain", headers={"Accept": "application/json"})

    assert response.status_code == 502
    diagnostic_id = response.get_json()["diagnostic_id"]
    assert response.headers[DIAGNOSTIC_ID_HEADER] == diagnostic_id

    log_text = logs.text()
    # The id and the full internal traceback are recorded server-side...
    assert diagnostic_id in log_text
    assert secret in log_text
    # ...but the raw internal text never reaches the client.
    assert secret not in response.data.decode("utf-8")
    assert any(diagnostic_id in record.getMessage() for record in logs.records)


def test_after_request_headers_still_apply_to_diagnostic_response(app, client):
    @app.after_request
    def add_header(response):
        response.headers["X-After-Request"] = "applied"
        return response

    @app.route("/biz")
    def biz():
        raise BusinessError("nope")

    response = client.get("/biz", headers={"Accept": "application/json"})
    assert response.status_code == 400
    assert response.headers["X-After-Request"] == "applied"
    assert response.headers[DIAGNOSTIC_ID_HEADER]


def test_business_error_in_blueprint_uses_diagnostic_pipeline(app, client):
    blueprint = flask.Blueprint("api", __name__)

    @blueprint.route("/item")
    def item():
        raise BusinessError("item missing", category="item_missing", status_code=404)

    app.register_blueprint(blueprint, url_prefix="/api")

    response = client.get("/api/item", headers={"Accept": "application/json"})
    assert response.status_code == 404
    assert response.get_json()["category"] == "item_missing"
    assert response.headers[DIAGNOSTIC_ID_HEADER]


def test_custom_handler_can_reuse_diagnostic_renderer(app, client):
    app.testing = False

    @app.errorhandler(ValueError)
    def handle_value(value_error):
        diagnostic = classify_error(value_error)
        ctx = app_ctx._get_current_object()
        return app.render_error_diagnostic(ctx, diagnostic)

    @app.route("/value")
    def value_route():
        raise ValueError("internal detail")

    response = client.get("/value", headers={"Accept": "application/json"})
    assert response.status_code == 500
    data = response.get_json()
    assert data["category"] == "internal_error"
    assert "internal detail" not in response.data.decode()
    assert response.headers[DIAGNOSTIC_ID_HEADER] == data["diagnostic_id"]


# ---------------------------------------------------------------------------
# Recursion / double-log containment when error handling itself fails
# ---------------------------------------------------------------------------


def test_broken_catchall_handler_is_contained_without_reentry_or_double_log(
    app, client
):
    app.testing = False
    app.config["PROPAGATE_EXCEPTIONS"] = False
    handler_calls: list[str] = []

    @app.errorhandler(Exception)
    def broken_catchall(error):
        handler_calls.append(type(error).__name__)
        raise RuntimeError("broken handler boom SECRET")

    @app.route("/boom")
    def boom():
        raise BusinessError("业务失败", category="biz")

    with capture_logs() as logs:
        response = client.get("/boom", headers={"Accept": "application/json"})

    # The client always gets a safe built-in diagnostic 500...
    assert response.status_code == 500
    assert response.mimetype == "application/json"
    data = response.get_json()
    assert data["category"] == "internal_error"
    assert data["message"] == "The server encountered an unexpected error."
    diagnostic_id = data["diagnostic_id"]
    assert response.headers[DIAGNOSTIC_ID_HEADER] == diagnostic_id
    assert _DIAGNOSTIC_ID_RE.fullmatch(diagnostic_id)

    # ...with no internal handler text leaked...
    body = response.data.decode("utf-8")
    assert "broken handler boom" not in body
    assert "SECRET" not in body

    # ...the same broken handler was entered exactly once (no recursive
    # re-entry through the InternalServerError lookup)...
    assert handler_calls == ["BusinessError"]

    # ...and the boundary exception was logged exactly once, keyed by the id.
    boundary = [
        record
        for record in logs.records
        if record.getMessage().startswith("Exception on /boom [GET]")
    ]
    assert len(boundary) == 1
    assert diagnostic_id in boundary[0].getMessage()


def test_broken_catchall_handler_html_fallback_is_safe(app, client):
    app.testing = False

    @app.errorhandler(Exception)
    def broken_catchall(error):
        raise RuntimeError("handler exploded")

    @app.route("/boom")
    def boom():
        raise BusinessError("业务失败")

    response = client.get("/boom", headers={"Accept": "text/html"})
    assert response.status_code == 500
    assert response.mimetype == "text/html"
    body = response.data.decode("utf-8")
    assert "Internal Server Error" in body
    assert response.headers[DIAGNOSTIC_ID_HEADER] in body
    assert "handler exploded" not in body


def test_broken_500_handler_is_contained_and_later_requests_keep_working(app, client):
    app.testing = False
    five_hundred_calls: list[int] = []

    @app.errorhandler(500)
    def broken_500(error):
        five_hundred_calls.append(1)
        raise RuntimeError("500 handler broken SECRET")

    @app.route("/value")
    def value_route():
        raise ValueError("view boom")

    @app.route("/ok")
    def ok():
        return "still alive"

    with capture_logs() as logs:
        failure = client.get("/value", headers={"Accept": "text/html"})

    assert failure.status_code == 500
    body = failure.data.decode("utf-8")
    assert "Internal Server Error" in body
    assert "500 handler broken" not in body
    assert "SECRET" not in body
    assert failure.headers[DIAGNOSTIC_ID_HEADER]

    # The registered 500 handler ran exactly once.
    assert len(five_hundred_calls) == 1

    # The original view failure has exactly one boundary log line; the
    # secondary handler failure is a separate, explicitly contained event.
    boundary = [
        record
        for record in logs.records
        if record.getMessage().startswith("Exception on /value [GET]")
    ]
    assert len(boundary) == 1

    # The application is not left in a broken state.
    recovery = client.get("/ok")
    assert recovery.status_code == 200
    assert recovery.data == b"still alive"


def test_wsgi_direct_broken_handler_always_returns_a_response(app):
    app.testing = False

    @app.errorhandler(Exception)
    def broken_catchall(error):
        raise RuntimeError("wsgi handler failure")

    @app.route("/wsgi-boom")
    def wsgi_boom():
        raise BusinessError("wsgi business")

    environ = EnvironBuilder(
        path="/wsgi-boom", headers={"Accept": "application/json"}
    ).get_environ()
    captured: dict[str, str | list[tuple[str, str]]] = {}

    def start_response(status, headers, exc_info=None):
        captured["status"] = status
        captured["headers"] = headers

    chunks = list(app(environ, start_response))
    body = b"".join(chunks)

    assert captured["status"].startswith("500")  # type: ignore[union-attr]
    assert "INTERNAL SERVER ERROR" in captured["status"].upper()  # type: ignore[union-attr]
    assert b'"category":"internal_error"' in body.replace(b" ", b"")
    assert b"diagnostic_id" in body
    header_names = {
        name.lower()
        for name, _value in captured["headers"]  # type: ignore[union-attr]
    }
    assert DIAGNOSTIC_ID_HEADER.lower() in header_names


# ---------------------------------------------------------------------------
# Compatibility: existing call patterns, config, debug and cancellation
# ---------------------------------------------------------------------------


def test_registered_business_handler_takes_precedence(app, client):
    @app.errorhandler(BusinessError)
    def handle_business(error):
        return flask.jsonify({"handled": True, "category": error.category}), 422

    @app.route("/biz")
    def biz():
        raise BusinessError("ignored by default", status_code=409)

    response = client.get("/biz", headers={"Accept": "application/json"})
    assert response.status_code == 422
    assert response.get_json() == {"handled": True, "category": "business_error"}
    assert DIAGNOSTIC_ID_HEADER not in response.headers


def test_legacy_string_error_handler_behavior_unchanged(app, client):
    @app.errorhandler(ValueError)
    def handle_value_error(error):
        return f"legacy: {type(error).__name__}"

    @app.route("/value")
    def value_route():
        raise ValueError("secret detail")

    response = client.get("/value")
    # Existing semantics: a plain string handler return keeps status 200 and
    # the exact body produced by the handler.
    assert response.status_code == 200
    assert response.data == b"legacy: ValueError"


def test_success_json_still_uses_custom_json_provider(app, client):
    dumps_calls: list[object] = []

    class SpyProvider(flask.json.provider.DefaultJSONProvider):
        def dumps(self, obj, **kwargs):
            dumps_calls.append(obj)
            return super().dumps(obj, **kwargs)

    app.json = SpyProvider(app)

    @app.route("/ok")
    def ok():
        return {"answer": 42}

    @app.route("/biz")
    def biz():
        raise BusinessError("provider message")

    success = client.get("/ok")
    assert success.status_code == 200
    assert success.get_json() == {"answer": 42}

    failure = client.get("/biz", headers={"Accept": "application/json"})
    assert failure.status_code == 400
    assert failure.get_json()["message"] == "provider message"

    # Both the success dict response and the diagnostic envelope went through
    # the configured provider.
    assert len(dumps_calls) >= 2


def test_diagnostic_json_render_failure_falls_back_to_safe_json(
    app, client, monkeypatch
):
    app.testing = False

    def broken_response(*args, **kwargs):
        raise RuntimeError("provider implementation broken")

    monkeypatch.setattr(app.json, "response", broken_response)

    @app.route("/biz")
    def biz():
        raise BusinessError("fixed correlation", diagnostic_id="fixed-id-123")

    response = client.get("/biz", headers={"Accept": "application/json"})
    assert response.status_code == 400
    assert response.mimetype == "application/json"
    data = response.get_json()
    assert data["diagnostic_id"] == "fixed-id-123"
    assert data["message"] == "fixed correlation"
    assert response.headers[DIAGNOSTIC_ID_HEADER] == "fixed-id-123"


def test_config_opt_in_diagnostic_for_generic_unhandled_error(app, client):
    app.testing = False
    app.config["ERROR_DIAGNOSTIC_RESPONSES"] = True

    @app.route("/generic")
    def generic():
        raise ValueError("generic internal detail")

    json_response = client.get("/generic", headers={"Accept": "application/json"})
    assert json_response.status_code == 500
    data = json_response.get_json()
    assert data["category"] == "internal_error"
    assert _DIAGNOSTIC_ID_RE.fullmatch(data["diagnostic_id"])
    assert "generic internal detail" not in json_response.data.decode()

    html_response = client.get("/generic", headers={"Accept": "text/html"})
    assert html_response.status_code == 500
    assert html_response.mimetype == "text/html"
    html_body = html_response.data.decode()
    assert "Internal Server Error" in html_body
    assert "generic internal detail" not in html_body


def test_default_generic_error_page_remains_classic(app, client):
    app.testing = False

    @app.route("/generic")
    def generic():
        raise ValueError("boom")

    response = client.get("/generic")
    assert response.status_code == 500
    assert response.mimetype == "text/html"
    assert b"Internal Server Error" in response.data
    assert DIAGNOSTIC_ID_HEADER not in response.headers


def test_debug_mode_still_propagates_handler_failure(app, client):
    app.debug = True

    @app.errorhandler(Exception)
    def broken_catchall(error):
        raise RuntimeError("debug recursion failure")

    @app.route("/boom")
    def boom():
        raise ValueError("view error")

    # In debug/propagate mode the exception reaches the test client so the
    # interactive debugger behavior is preserved; containment is skipped.
    with pytest.raises(RuntimeError, match="debug recursion failure"):
        client.get("/boom")


def test_explicit_propagate_exceptions_reraises(app, client):
    app.testing = False
    app.config["PROPAGATE_EXCEPTIONS"] = True

    @app.route("/x")
    def x():
        raise RuntimeError("propagate me")

    with pytest.raises(RuntimeError, match="propagate me"):
        client.get("/x")


def test_active_cancellation_is_not_converted_to_error_response(app, client):
    import asyncio

    app.testing = False

    @app.route("/cancel")
    def cancel():
        # CancelledError is a BaseException in Python 3.8+; it must bypass
        # the Exception-based error pipeline and remain distinguishable.
        raise asyncio.CancelledError("client disconnected")

    with capture_logs() as logs:
        with pytest.raises(asyncio.CancelledError, match="client disconnected"):
            client.get("/cancel")

    assert not [
        record
        for record in logs.records
        if record.getMessage().startswith("Exception on /cancel")
    ]


# ---------------------------------------------------------------------------
# Teardown lifecycle and duplicate submission / recovery semantics
# ---------------------------------------------------------------------------


def test_teardown_runs_for_success_and_business_error(app, client):
    seen: list[str | None] = []

    @app.teardown_request
    def record_teardown(exc):
        seen.append(type(exc).__name__ if exc is not None else None)

    @app.route("/ok")
    def ok():
        return "fine"

    @app.route("/biz")
    def biz():
        raise BusinessError("handled business failure")

    assert client.get("/ok").status_code == 200
    assert client.get("/biz", headers={"Accept": "application/json"}).status_code == 400
    # Both outcomes are finalized inside dispatch, so teardown sees no
    # escaping exception (matching handled-error semantics).
    assert seen == [None, None]


def test_teardown_receives_contained_handler_failure_once(app, client):
    app.testing = False
    seen: list[str | None] = []

    @app.teardown_request
    def record_teardown(exc):
        seen.append(type(exc).__name__ if exc is not None else None)

    @app.errorhandler(Exception)
    def broken_catchall(error):
        raise RuntimeError("teardown should see this")

    @app.route("/boom")
    def boom():
        raise BusinessError("boom")

    response = client.get("/boom", headers={"Accept": "application/json"})
    assert response.status_code == 500
    # The handler failure escaped dispatch as the request error, so the
    # request teardown receives it exactly once.
    assert seen == ["RuntimeError"]


def test_duplicate_submissions_with_correlation_key_are_correlatable(diag_app, client):
    @diag_app.route("/submit", methods=["POST"])
    def submit():
        correlation = flask.request.headers.get(
            "X-Idempotency-Key"
        ) or flask.request.args.get("cid")
        raise BusinessError(
            "duplicate submission rejected",
            category="duplicate_submission",
            status_code=409,
            diagnostic_id=correlation,
            details={"retryable": True},
        )

    headers = {"Accept": "application/json", "X-Idempotency-Key": "idem-key-abc123"}
    first = client.post("/submit", headers=headers)
    second = client.post("/submit", headers=headers)

    assert first.status_code == second.status_code == 409
    first_data = first.get_json()
    second_data = second.get_json()
    # The same caller-supplied correlation id makes the duplicate pair
    # traceable as one logical submission...
    assert first_data["diagnostic_id"] == "idem-key-abc123"
    assert second_data["diagnostic_id"] == "idem-key-abc123"
    assert first.headers[DIAGNOSTIC_ID_HEADER] == "idem-key-abc123"
    assert second.headers[DIAGNOSTIC_ID_HEADER] == "idem-key-abc123"
    assert first_data["category"] == second_data["category"] == "duplicate_submission"


def test_repeated_failures_get_distinct_ids_and_app_recovers(diag_app, client):
    first = client.get("/biz", headers={"Accept": "application/json"})
    second = client.get("/biz", headers={"Accept": "application/json"})

    first_id = first.get_json()["diagnostic_id"]
    second_id = second.get_json()["diagnostic_id"]
    assert first_id != second_id
    assert _DIAGNOSTIC_ID_RE.fullmatch(first_id)
    assert _DIAGNOSTIC_ID_RE.fullmatch(second_id)

    # Confirmed success state is unaffected by the failed attempts.
    recovery = client.get("/ok")
    assert recovery.status_code == 200
    assert recovery.get_json() == {"status": "ok"}
