"""Lifecycle contract for streamed responses (UID 1122).

A streaming response has two independent lifecycles:

* the request/application context, which is pushed when the WSGI call starts
  and owns the ``teardown_request`` / ``teardown_appcontext`` callbacks;
* the response iteration, which ends when the generator is exhausted
  (success), raises (failure), or is closed early by the server because the
  client disconnected (cancellation).

Flask must submit the request teardown exactly once per request, with the
correct app/request proxies visible, for all three terminal outcomes. The
primary error must be preserved even if teardown callbacks raise, generators
and temporary resources must be released, and repeated requests must not
accumulate callbacks, permits, signal receivers or contexts. Ordinary short
responses, nested contexts, the test client (including context preservation)
and contextvar visibility must keep working.
"""

from __future__ import annotations

import gc
import queue
import threading

import pytest

import flask
from flask.globals import _cv_app
from flask.testing import EnvironBuilder


def _environ(app: flask.Flask, path: str = "/stream") -> dict:
    builder = EnvironBuilder(app, path)

    try:
        return builder.get_environ()
    finally:
        builder.close()


def _start_response(records: dict | None = None):
    def start_response(status, headers, exc_info=None):
        if records is not None:
            records["status"] = status
            records["headers"] = headers
        return lambda data: None

    return start_response


def _wsgi_stream(app: flask.Flask, path: str = "/stream"):
    """Call the WSGI app directly, as a server would, and return the iterator."""
    return app(_environ(app, path), _start_response())


def _teardown_record(records: list, name: str):
    def record(exc):
        records.append(
            (
                name,
                type(exc).__name__ if exc is not None else None,
                flask.has_request_context(),
                flask.current_app.name if flask.has_app_context() else None,
                flask.request.path if flask.has_request_context() else None,
                threading.current_thread().name,
            )
        )

    return record


def test_short_response_teardown_once_with_correct_context(app, client):
    records: list = []
    app.teardown_request(_teardown_record(records, "request"))
    app.teardown_appcontext(_teardown_record(records, "app"))

    @app.route("/short")
    def short():
        flask.g.marker = "g-value"
        return "ok"

    rv = client.get("/short")

    assert rv.status_code == 200
    assert rv.data == b"ok"
    assert [r[0] for r in records].count("request") == 1
    assert [r[0] for r in records].count("app") == 1

    request_record = next(r for r in records if r[0] == "request")
    _, exc_name, has_request, app_name, path, _thread = request_record
    assert exc_name is None
    assert has_request is True
    assert app_name == "flask_test"
    assert path == "/short"

    app_record = next(r for r in records if r[0] == "app")
    assert app_record[2] is True and app_record[3] == "flask_test"
    assert _cv_app.get(None) is None


def test_raw_stream_gets_context_and_teardown_runs_after_body(app, client):
    order: list = []

    @app.teardown_request
    def teardown(exc):
        order.append(("teardown", exc))

    @app.route("/stream")
    def stream():
        flask.g.stream_marker = 42

        def generate():
            order.append(
                (
                    "gen-start",
                    flask.request.args["name"],
                    flask.g.stream_marker,
                    flask.current_app.name,
                )
            )
            yield b"a"
            yield flask.request.args["name"].encode()
            order.append(("gen-end",))

        return flask.Response(generate())

    rv = client.get("/stream?name=Ada")

    assert rv.data == b"aAda"
    assert order[0] == ("gen-start", "Ada", 42, "flask_test")
    assert ("gen-end",) in order
    assert [item[0] for item in order].count("teardown") == 1
    # Teardown is submitted after the generator finished, with no error.
    assert order[-1][0] == "teardown"
    assert order[-1][1] is None
    assert _cv_app.get(None) is None


def test_wsgi_direct_success_result_is_observable(app):
    @app.route("/stream")
    def stream():
        def generate():
            yield b"ok"
            yield b"!"

        return flask.Response(generate())

    response_iter = _wsgi_stream(app)

    # The result is not published until iteration reaches its terminal state.
    assert response_iter.result is None
    assert b"".join(response_iter) == b"ok!"
    assert response_iter.result.state == "success"
    assert response_iter.result.error is None
    assert response_iter.result.teardown_errors == []
    assert response_iter.released is True

    # Closing after exhaustion is a harmless idempotent no-op for teardown.
    response_iter.close()
    response_iter.close()


def test_wsgi_direct_cancel_result_releases_generator_and_teardown(app):
    records: list = []
    app.teardown_request(_teardown_record(records, "request"))
    app.teardown_appcontext(_teardown_record(records, "app"))
    finally_ran = threading.Event()
    close_count = {"n": 0}

    @app.route("/stream")
    def stream():
        def generate():
            try:
                yield b"first"
                for _ in range(1000):
                    yield b"chunk"
            finally:
                close_count["n"] += 1
                finally_ran.set()

        return flask.Response(generate())

    response_iter = _wsgi_stream(app)
    assert next(response_iter) == b"first"

    # A server closing the iterator mid-stream is a client disconnect.
    response_iter.close()

    assert finally_ran.wait(2)
    assert close_count["n"] == 1
    assert response_iter.result.state == "cancelled"
    assert isinstance(response_iter.result.error, GeneratorExit)
    assert response_iter.released is True

    # Repeated close must not run cleanup or teardown a second time.
    response_iter.close()
    gc.collect()
    assert close_count["n"] == 1
    assert [r[0] for r in records].count("request") == 1
    assert [r[0] for r in records].count("app") == 1
    request_record = next(r for r in records if r[0] == "request")
    assert request_record[1] == "GeneratorExit"
    assert request_record[2] is True and request_record[4] == "/stream"


def test_client_disconnect_by_closing_response_releases_resources(app, client):
    released: list = []
    records: list = []
    app.teardown_request(_teardown_record(records, "request"))

    @app.route("/stream")
    def stream():
        def generate():
            try:
                yield b"chunk0"
                yield b"chunk1"
            finally:
                released.append("generator-finally")

        return flask.Response(generate())

    rv = client.get("/stream", buffered=False)
    iterator = iter(rv.response)
    next(iterator)

    # The test client response close mirrors the WSGI server calling close().
    rv.close()
    gc.collect()

    assert "generator-finally" in released
    assert [r[0] for r in records].count("request") == 1
    record = records[0]
    assert record[1] == "GeneratorExit"
    assert record[2] is True and record[4] == "/stream"
    assert _cv_app.get(None) is None


def test_stream_failure_preserves_primary_error_and_teardown_receives_it(app):
    primary = ValueError("stream-boom")
    seen: list = []

    @app.teardown_request
    def teardown(exc):
        seen.append(exc)

    @app.route("/stream")
    def stream():
        def generate():
            yield b"ok"
            raise primary

        return flask.Response(generate())

    response_iter = _wsgi_stream(app)
    assert next(response_iter) == b"ok"

    with pytest.raises(ValueError, match="stream-boom") as exc_info:
        list(response_iter)

    assert exc_info.value is primary
    assert response_iter.result.state == "failure"
    assert response_iter.result.error is primary
    assert seen == [primary]

    # Closing after the failure does not submit teardown again.
    response_iter.close()
    assert seen == [primary]


def test_teardown_error_does_not_replace_primary_stream_error(app):
    primary = ValueError("primary-stream-error")

    @app.teardown_request
    def failing_teardown(exc):
        raise RuntimeError("teardown-boom")

    @app.route("/stream")
    def stream():
        def generate():
            yield b"ok"
            raise primary

        return flask.Response(generate())

    response_iter = _wsgi_stream(app)
    next(response_iter)

    with pytest.raises(ValueError) as exc_info:
        list(response_iter)

    # The original stream error is the one the caller observes.
    assert exc_info.value is primary
    assert response_iter.result.teardown_errors
    notes = getattr(primary, "__notes__", [])
    assert any("teardown" in note for note in notes)


def test_teardown_error_on_successful_stream_still_raises_group(app):
    @app.teardown_request
    def failing_teardown(exc):
        raise RuntimeError("teardown-boom")

    @app.route("/stream")
    def stream():
        def generate():
            yield b"ok"

        return flask.Response(generate())

    response_iter = _wsgi_stream(app)

    with pytest.raises(BaseExceptionGroup, match="context teardown"):
        list(response_iter)

    assert response_iter.result.state == "success"
    assert response_iter.result.teardown_errors


def test_preserved_client_runs_teardown_once_for_read_stream(app, client):
    counts = {"request": 0, "app": 0}

    @app.teardown_request
    def count_request(exc):
        counts["request"] += 1

    @app.teardown_appcontext
    def count_app(exc):
        counts["app"] += 1

    @app.route("/stream")
    def stream():
        def generate():
            yield b"a"
            yield b"b"

        return flask.Response(generate())

    with client:
        rv = client.get("/stream")
        assert rv.data == b"ab"

    # The client's preserved-context stack re-pushes the same context, but
    # the request teardown is submitted exactly once.
    assert counts == {"request": 1, "app": 1}
    assert _cv_app.get(None) is None


def test_preserved_client_unread_stream_close_runs_teardown_once(app, client):
    counts = {"request": 0, "app": 0}

    @app.teardown_request
    def count_request(exc):
        counts["request"] += 1

    @app.teardown_appcontext
    def count_app(exc):
        counts["app"] += 1

    @app.route("/stream")
    def stream():
        def generate():
            yield b"a"
            for _ in range(100):
                yield b"b"

        return flask.Response(generate())

    with client:
        rv = client.get("/stream", buffered=False)
        rv.close()

    assert counts == {"request": 1, "app": 1}


def test_repeated_streams_release_permits_and_do_not_accumulate_listeners(app, client):
    permits = threading.Semaphore(2)
    held = {"count": 0}

    class Resource:
        def __init__(self):
            self.close_count = 0

        def acquire(self):
            permits.acquire()
            held["count"] += 1

        def release(self):
            held["count"] -= 1
            permits.release()

        def close(self):
            self.close_count += 1
            self.release()

    resources: list[Resource] = []
    teardown_count = 0
    popped_count = 0

    @app.teardown_request
    def count_teardown(exc):
        nonlocal teardown_count
        teardown_count += 1

    def on_appcontext_popped(sender, **kwargs):
        nonlocal popped_count
        popped_count += 1

    flask.appcontext_popped.connect(on_appcontext_popped, app)

    try:

        @app.route("/stream")
        def stream():
            resource = Resource()
            resource.acquire()
            resources.append(resource)

            def generate():
                try:
                    for i in range(5):
                        yield str(i).encode()
                finally:
                    resource.close()

            return flask.Response(generate())

        for _ in range(25):
            rv = client.get("/stream")
            assert rv.data == b"01234"
            rv.close()

        assert teardown_count == 25
        assert popped_count == 25
        assert held["count"] == 0
        assert permits._value == 2  # noqa: SLF001
        assert all(resource.close_count == 1 for resource in resources)
        assert len(resources) == 25
    finally:
        flask.appcontext_popped.disconnect(on_appcontext_popped, app)


def test_abandoned_iterator_finalized_on_another_thread_does_not_strand_context(app):
    records: list = []

    @app.teardown_request
    def teardown_request(exc):
        records.append(
            (
                "teardown",
                type(exc).__name__ if exc is not None else None,
                flask.has_request_context(),
                flask.request.path if flask.has_request_context() else None,
                threading.current_thread().name,
            )
        )

    @app.teardown_appcontext
    def teardown_app(exc):
        records.append(("app-teardown", type(exc).__name__ if exc else None))

    @app.route("/stream")
    def stream():
        def generate():
            try:
                yield b"c0"
                for _ in range(100):
                    yield b"chunk"
            finally:
                records.append(("generator-finally", threading.current_thread().name))

        return flask.Response(generate())

    handed: queue.Queue = queue.Queue()

    def worker():
        response_iter = _wsgi_stream(app, "/stream")
        assert next(response_iter) == b"c0"
        # Transfer ownership of the iterator to the test thread, like server
        # machinery that retains the response iterator past the worker call.
        handed.put(response_iter)

    worker_thread = threading.Thread(target=worker, name="lifecycle-worker")
    worker_thread.start()
    response_iter = handed.get(timeout=5)
    worker_thread.join(timeout=5)
    assert not worker_thread.is_alive()

    # The worker thread's contextvar state was balanced by the WSGI pop.
    # Dropping the last reference on the test thread finalizes the iterator
    # there; teardown must still see the correct context instead of raising
    # a cross-context ContextVar error or leaving the context stranded.
    del response_iter
    gc.collect()

    assert any(item[0] == "generator-finally" for item in records)
    teardown_records = [item for item in records if item[0] == "teardown"]
    app_records = [item for item in records if item[0] == "app-teardown"]
    assert len(teardown_records) == 1
    assert len(app_records) == 1

    _name, exc_name, has_request, path, thread_name = teardown_records[0]
    assert exc_name == "GeneratorExit"
    assert has_request is True
    assert path == "/stream"
    assert thread_name == threading.current_thread().name

    # No context remains active on the test thread, and a later request works.
    assert _cv_app.get(None) is None
    rv = app.test_client().get("/stream")
    assert rv.data.startswith(b"c0") and rv.data.endswith(b"chunk")
    rv.close()
    assert _cv_app.get(None) is None


def test_nested_app_context_and_client_each_submit_their_teardown(app, client):
    request_teardowns = 0
    app_teardowns = 0

    @app.teardown_request
    def count_request(exc):
        nonlocal request_teardowns
        request_teardowns += 1

    @app.teardown_appcontext
    def count_app(exc):
        nonlocal app_teardowns
        app_teardowns += 1

    @app.route("/stream")
    def stream():
        def generate():
            yield b"ok"

        return flask.Response(generate())

    with app.app_context():
        rv = client.get("/stream")
        assert rv.data == b"ok"
        rv.close()

    # One request context (request + app teardown) plus the outer app context.
    assert request_teardowns == 1
    assert app_teardowns == 2


def test_stream_with_context_custom_close_called_once_on_disconnect(app, client):
    close_calls: list = []

    class CustomIterator:
        def __init__(self, generator):
            self._generator = generator

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._generator)

        def close(self):
            close_calls.append(1)

    @app.route("/")
    def index():
        def generate():
            yield b"a"
            yield b"b"

        return flask.Response(flask.stream_with_context(CustomIterator(generate())))

    rv = client.get("/", buffered=False)
    next(iter(rv.response))
    rv.close()
    gc.collect()

    assert sum(close_calls) == 1


def test_contextvar_visibility_inside_teardown_matches_request(app, client):
    seen: dict = {}

    @app.teardown_request
    def teardown(exc):
        seen["app"] = flask.current_app._get_current_object()
        seen["request"] = flask.request._get_current_object()
        seen["path"] = flask.request.path
        seen["g"] = flask.g.get("trace_marker")

    @app.route("/stream")
    def stream():
        flask.g.trace_marker = "marker-value"

        def generate():
            yield b"done"

        return flask.Response(generate())

    rv = client.get("/stream")
    assert rv.data == b"done"
    assert seen["app"] is app
    assert seen["path"] == "/stream"
    assert seen["g"] == "marker-value"
    assert _cv_app.get(None) is None
