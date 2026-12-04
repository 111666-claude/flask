"""Atomic registration of nested Blueprint trees.

A single ``app.register_blueprint(root)`` call may register a whole tree of
nested blueprints.  If any node of the tree fails validation (a conflicting
dotted name, a duplicate endpoint with a different view, an invalid URL rule,
...) the whole registration must be rolled back so that no partial routes,
endpoints, hooks or blueprint entries remain.  The raised error must describe
the complete blueprint chain that was being registered.
"""

from __future__ import annotations

import pytest

import flask


def _registry_snapshot(app: flask.Flask) -> dict[str, object]:
    return {
        "blueprints": dict(app.blueprints),
        "view_functions": dict(app.view_functions),
        "rules": [
            (r.rule, r.endpoint, tuple(sorted(r.methods or ())))
            for r in app.url_map.iter_rules()
        ],
        "before": {k: list(v) for k, v in app.before_request_funcs.items()},
        "after": {k: list(v) for k, v in app.after_request_funcs.items()},
        "teardown": {k: list(v) for k, v in app.teardown_request_funcs.items()},
        "error_handlers": {
            scope: {code: dict(handlers) for code, handlers in codes.items()}
            for scope, codes in app.error_handler_spec.items()
        },
    }


def _assert_clean(snapshot_before, snapshot_after) -> None:
    assert snapshot_after["blueprints"] == snapshot_before["blueprints"]
    assert snapshot_after["view_functions"] == snapshot_before["view_functions"]
    assert snapshot_after["rules"] == snapshot_before["rules"]
    assert snapshot_after["before"] == snapshot_before["before"]
    assert snapshot_after["after"] == snapshot_before["after"]
    assert snapshot_after["teardown"] == snapshot_before["teardown"]
    assert snapshot_after["error_handlers"] == snapshot_before["error_handlers"]


def test_deep_endpoint_collision_rolls_back_and_reports_chain(app, client):
    @app.route("/app-only")
    def app_only():
        return "app"

    root = flask.Blueprint("root", __name__, url_prefix="/root")
    child = flask.Blueprint("child", __name__, url_prefix="/child")
    grand = flask.Blueprint("grand", __name__, url_prefix="/grand")

    @root.route("/root-page")
    def root_page():
        return "root"

    @child.before_request
    def child_before():
        pass

    @child.after_request
    def child_after(response):
        return response

    @child.route("/child-page")
    def child_page():
        return "child"

    @grand.route("/dup", endpoint="dup")
    def grand_dup_a():
        return "a"

    # Second rule on the same deepest blueprint reuses the full endpoint
    # ``root.child.grand.dup`` with a different view function.
    @grand.route("/dup-other", endpoint="dup")
    def grand_dup_b():
        return "b"

    child.register_blueprint(grand, url_prefix="/grand")
    root.register_blueprint(child, url_prefix="/child")

    before = _registry_snapshot(app)

    with pytest.raises(AssertionError) as exc_info:
        app.register_blueprint(root, url_prefix="/root")

    message = str(exc_info.value)
    # The original error category and text are preserved.
    assert "View function mapping is overwriting an existing endpoint" in message
    # The complete chain is named, not just the local endpoint.
    assert "root" in message and "child" in message and "grand" in message
    assert "root.child.grand" in message

    after = _registry_snapshot(app)
    _assert_clean(before, after)

    # A repeated attempt (before any request has been served) reproduces the
    # same failure with the full chain rather than a residue-induced
    # "already registered" masking the deep conflict.
    with pytest.raises(AssertionError) as exc_info2:
        app.register_blueprint(root, url_prefix="/root")
    assert "root.child.grand" in str(exc_info2.value)
    _assert_clean(before, _registry_snapshot(app))

    # A corrected, distinct tree can still be registered successfully after
    # the rolled-back failure.
    root2 = flask.Blueprint("root2", __name__, url_prefix="/root2")
    child2 = flask.Blueprint("child2", __name__, url_prefix="/child2")
    grand2 = flask.Blueprint("grand2", __name__, url_prefix="/grand2")

    @grand2.route("/ok")
    def grand_ok():
        return "grand-ok"

    child2.register_blueprint(grand2)
    root2.register_blueprint(child2)
    app.register_blueprint(root2)

    # The app and its pre-existing routes keep working after the failure, the
    # failed tree's routes are absent, and the corrected tree serves.
    response = client.get("/app-only")
    assert response.status_code == 200
    assert response.data == b"app"
    assert client.get("/root/root-page").status_code == 404
    assert client.get("/root/child/child-page").status_code == 404
    assert client.get("/root/child/grand/dup").status_code == 404

    response = client.get("/root2/child2/grand2/ok")
    assert response.status_code == 200
    assert response.data == b"grand-ok"


def test_deep_name_conflict_rolls_back_and_reports_chain(app):
    root = flask.Blueprint("root", __name__)
    child = flask.Blueprint("child", __name__)
    grand = flask.Blueprint("grand", __name__)
    grand_alt = flask.Blueprint("grand", __name__)

    @grand.route("/a")
    def grand_a():
        return "a"

    @grand_alt.route("/b")
    def grand_b():
        return "b"

    child.register_blueprint(grand, url_prefix="/grand")
    # Same resolved dotted name ``root.child.grand`` via an explicit name.
    child.register_blueprint(grand_alt, name="grand", url_prefix="/grand-alt")
    root.register_blueprint(child)

    before = _registry_snapshot(app)
    with pytest.raises(ValueError) as exc_info:
        app.register_blueprint(root)

    message = str(exc_info.value)
    assert "already registered" in message
    assert "root" in message and "child" in message and "grand" in message
    assert "root.child.grand" in message

    _assert_clean(before, _registry_snapshot(app))

    # Retry gives the same chain-rich error rather than a root-level conflict.
    with pytest.raises(ValueError) as exc_info2:
        app.register_blueprint(root)
    assert "root.child.grand" in str(exc_info2.value)
    _assert_clean(before, _registry_snapshot(app))


def test_failed_nested_registration_keeps_hooks_and_map_intact(app, client):
    @app.before_request
    def app_before():
        flask.g.setdefault("events", []).append("app-before")

    root = flask.Blueprint("root", __name__)
    child = flask.Blueprint("child", __name__)

    @root.before_request
    def root_before():
        flask.g.setdefault("events", []).append("root-before")

    @child.before_request
    def child_before():
        flask.g.setdefault("events", []).append("child-before")

    @child.route("/ok")
    def child_ok():
        return ", ".join(flask.g.events)

    @child.route("/bad", endpoint="dup")
    def bad_one():
        return "1"

    @child.route("/bad2", endpoint="dup")
    def bad_two():
        return "2"

    root.register_blueprint(child)
    with pytest.raises(AssertionError):
        app.register_blueprint(root)

    # No blueprint-scoped hooks leaked into the app.
    assert all(name not in app.before_request_funcs for name in ("root", "root.child"))
    assert len(app.before_request_funcs[None]) == 1  # only the app hook

    # App hook still runs for subsequent requests.
    response = client.get("/missing")
    assert response.status_code == 404


def test_single_layer_blueprint_success_unchanged(app, client):
    bp = flask.Blueprint("bp", __name__, url_prefix="/bp")

    @bp.get("/hello")
    def hello():
        return flask.request.endpoint

    app.register_blueprint(bp)
    response = client.get("/bp/hello")
    assert response.status_code == 200
    assert response.data == b"bp.hello"
    assert "bp" in app.blueprints


def test_subdomain_converter_and_405_compatibility(app, client):
    app.subdomain_matching = True
    app.config["SERVER_NAME"] = "example.test"

    root = flask.Blueprint("root", __name__, subdomain="api")
    child = flask.Blueprint("child", __name__, url_prefix="/v1")

    @child.route("/item/<int:item_id>")
    def item(item_id):
        return f"item-{item_id}-{flask.request.endpoint}"

    @child.post("/only-post")
    def only_post():
        return "posted"

    root.register_blueprint(child)
    app.register_blueprint(root)

    response = client.get("/v1/item/42", base_url="http://api.example.test")
    assert response.status_code == 200
    assert response.data == b"item-42-root.child.item"

    # Converter rejection still yields 404.
    response = client.get("/v1/item/not-an-int", base_url="http://api.example.test")
    assert response.status_code == 404

    # 405 behavior is preserved for method mismatches.
    response = client.get("/v1/only-post", base_url="http://api.example.test")
    assert response.status_code == 405
    response = client.post("/v1/only-post", base_url="http://api.example.test")
    assert response.status_code == 200
    assert response.data == b"posted"


def test_duplicate_same_blueprint_same_name_still_errors(app):
    bp = flask.Blueprint("bp", __name__)

    @bp.get("/")
    def index():
        return "index"

    app.register_blueprint(bp)
    with pytest.raises(ValueError, match="already registered"):
        app.register_blueprint(bp)

    # The successful registration still serves.
    response = app.test_client().get("/")
    assert response.status_code == 200
    assert response.data == b"index"


def test_failed_registration_does_not_block_later_registration(app, client):
    bad = flask.Blueprint("bad", __name__)

    @bad.route("/a", endpoint="x")
    def a():
        return "a"

    @bad.route("/b", endpoint="x")
    def b():
        return "b"

    with pytest.raises(AssertionError):
        app.register_blueprint(bad)

    good = flask.Blueprint("good", __name__)

    @good.get("/ok")
    def ok():
        return "ok"

    app.register_blueprint(good)
    assert client.get("/ok").data == b"ok"

    # The app's url map remains usable for building URLs.
    with app.test_request_context():
        assert flask.url_for("good.ok") == "/ok"


def test_invalid_converter_in_nested_tree_fails_atomically(app):
    root = flask.Blueprint("root", __name__)
    child = flask.Blueprint("child", __name__)

    @child.route("/thing/<no_such_converter:value>")
    def thing(value):
        return value

    root.register_blueprint(child)
    before = _registry_snapshot(app)
    with pytest.raises(LookupError, match="no_such_converter"):
        app.register_blueprint(root)
    _assert_clean(before, _registry_snapshot(app))


def test_commit_failure_from_record_callback_is_rolled_back(app, client):
    """The journal rollback covers failures raised by custom record callbacks
    during the real commit, not just conflicts caught during planning."""

    @app.route("/existing")
    def existing():
        return "existing"

    bp = flask.Blueprint("bp", __name__)

    def view():
        return "x"

    def record_then_fail(state):
        # The planning pass runs callbacks against the recording app; let it
        # record a route there.  During the real commit, mutate the app and
        # then raise so the transaction journal must undo the mutation.
        if type(state.app).__name__ == "_RecordingApp":
            state.add_url_rule("/planned", endpoint="planned", view_func=view)
            return

        state.app.add_url_rule(
            "/committed-then-fail",
            endpoint="committed_fail",
            view_func=view,
        )
        state.app.before_request_funcs.setdefault("bp-scope", []).append(lambda: None)
        raise RuntimeError("commit failure after mutation")

    bp.record(record_then_fail)

    before = _registry_snapshot(app)
    with pytest.raises(RuntimeError, match="commit failure after mutation"):
        app.register_blueprint(bp)

    after = _registry_snapshot(app)
    _assert_clean(before, after)
    assert app.blueprints == {}
    assert bp._got_registered_once is False

    # The pre-existing route still serves and the rolled-back rule is gone.
    assert client.get("/existing").data == b"existing"
    assert client.get("/committed-then-fail").status_code == 404
