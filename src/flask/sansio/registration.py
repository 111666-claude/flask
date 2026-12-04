"""Atomic, plan-first registration of Blueprint trees.

A call to :meth:`flask.Flask.register_blueprint` may register a whole tree of
nested blueprints in one traversal.  Historically the traversal mutated the
application as it went, so a conflict discovered at a deep node (a duplicate
dotted name, an endpoint reused with a different view, an invalid URL rule,
...) left the routes and hooks of the earlier nodes behind.

This module implements the two-phase registration described in the fix:

1. A :class:`RegistrationPlan` is resolved in full.  The tree is walked in the
   same depth-first order as :meth:`Blueprint.register`, every final dotted
   name and merged prefix/subdomain is computed, and the deferred callbacks are
   executed against a recording state so that every URL rule, hook and handler
   is known.  All naming, endpoint and rule validity checks run against the
   plan and the current application state before anything is committed.  The
   resulting plan is an immutable tuple of frozen node records.
2. The plan is committed through the original registration driver inside a
   :class:`_RegistrationTransaction` that journals every application registry
   the traversal touches.  If the commit raises (for example from a custom
   ``record`` callback), the journal is rolled back and the original error is
   re-raised with the complete Blueprint chain attached.

The planning pass never mutates the real application: its state's ``add_url_rule``
records :class:`PlannedRoute` objects and its recording application captures
the hook/handler/template registrations issued by the built-in deferred
callbacks.
"""

from __future__ import annotations

import typing as t
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType

from .blueprints import _resolve_nested_options
from .blueprints import BlueprintSetupState
from .scaffold import _endpoint_from_view_func
from .scaffold import Scaffold

if t.TYPE_CHECKING:  # pragma: no cover
    from werkzeug.routing import Rule

    from .. import typing as ft
    from .app import App
    from .blueprints import Blueprint

#: Application registries that store request hooks/processors as
#: ``{scope: [callable, ...]}`` and are extended in place while merging a
#: blueprint.
_HOOK_LIST_REGISTRIES: tuple[str, ...] = (
    "before_request_funcs",
    "after_request_funcs",
    "teardown_request_funcs",
    "url_default_functions",
    "url_value_preprocessors",
    "template_context_processors",
)

_JinjaSnapshot = tuple[
    dict[str, t.Any], dict[str, t.Any], dict[str, t.Any]
] | None


@dataclass(frozen=True)
class PlannedRoute:
    """A single URL rule that will be committed for a plan node."""

    rule: str
    endpoint: str
    view_func: ft.RouteCallable | None
    methods: frozenset[str]
    options: MappingProxyType[str, t.Any]


@dataclass(frozen=True)
class PlannedHook:
    kind: str
    scope: str | None
    func: t.Callable[..., t.Any]


@dataclass(frozen=True)
class PlannedErrorHandler:
    code_or_exception: type[Exception] | int
    exc_class: type[Exception]
    code: int | None
    func: ft.ErrorHandlerCallable


@dataclass(frozen=True)
class PlannedTemplateOp:
    kind: str
    name: str
    func: t.Callable[..., t.Any]


@dataclass(frozen=True)
class PlannedNode:
    """One blueprint in the resolved registration tree.

    ``chain`` is the tuple of registered local names from the top-level
    blueprint down to this node, e.g. ``("root", "child", "grand")``.  The
    full dotted registration name is ``name``.
    """

    blueprint: Blueprint
    chain: tuple[str, ...]
    name: str
    options: MappingProxyType[str, t.Any]
    url_prefix: str | None
    subdomain: str | None
    first_registration: bool
    routes: tuple[PlannedRoute, ...] = ()
    hooks: tuple[PlannedHook, ...] = ()
    error_handlers: tuple[PlannedErrorHandler, ...] = ()
    template_ops: tuple[PlannedTemplateOp, ...] = ()


@dataclass(frozen=True)
class RegistrationPlan:
    """The complete, immutable result of resolving one registration call."""

    root: Blueprint
    options: MappingProxyType[str, t.Any]
    nodes: tuple[PlannedNode, ...]

    @property
    def chain_names(self) -> tuple[tuple[str, ...], ...]:
        return tuple(node.chain for node in self.nodes)


def chain_suffix(chain: tuple[str, ...]) -> str:
    """Return the human-readable full-chain annotation for an error."""
    dotted = ".".join(chain)
    arrow = " -> ".join(chain)
    return (
        f"\nBlueprint registration chain: {arrow}"
        f" (full name: {dotted})"
    )


def append_chain_to_exception(exc: BaseException, chain: tuple[str, ...]) -> None:
    """Append the chain annotation to an exception's message in place."""
    suffix = chain_suffix(chain)
    if exc.args:
        message = str(exc.args[0])
        if "Blueprint registration chain:" not in message:
            exc.args = (f"{message}{suffix}", *exc.args[1:])
    else:
        exc.args = (suffix.lstrip("\n"),)


class _PlanContext:
    """Shared validation state for one plan build."""

    def __init__(self, app: App) -> None:
        self.app = app
        # A throwaway map sharing the application's converter registry.  Rules
        # are bound to it only to compile their parts and resolve converters;
        # nothing is added to the real map.
        try:
            self.validation_map = app.url_map_class(
                converters=app.url_map.converters,
                host_matching=app.url_map.host_matching,
            )
        except TypeError:  # pragma: no cover - custom map subclass
            from werkzeug.routing import Map

            self.validation_map = Map(converters=app.url_map.converters)

        # Mirrors ``app.blueprints`` as the live traversal would see it:
        # baseline entries plus names claimed by earlier plan nodes.
        self.claimed_names: dict[str, Blueprint] = dict(app.blueprints)
        # Mirrors ``app.view_functions`` for endpoint overwrite checks.
        self.claimed_endpoints: dict[str, t.Callable[..., t.Any] | None] = dict(
            app.view_functions
        )


def _plan_route(
    ctx: _PlanContext,
    chain: tuple[str, ...],
    *,
    rule: str,
    endpoint: str,
    view_func: ft.RouteCallable | None,
    options: dict[str, t.Any],
    defaults: t.Mapping[str, t.Any] | None,
) -> PlannedRoute:
    """Validate one resolved route and return its immutable record.

    The rule is prepared with the same helper used by
    :meth:`App.add_url_rule`, bound to the validation map (which compiles
    converters and rule syntax), and then checked for endpoint collisions in
    the same order as the live registration.
    """
    from .app import _build_url_rule

    route_options = dict(options)
    provide_automatic_options = route_options.pop(
        "provide_automatic_options", None
    )
    if defaults is not None:
        route_options["defaults"] = defaults
    route_options["endpoint"] = endpoint

    rule_obj: Rule = _build_url_rule(
        ctx.app,
        rule,
        endpoint,
        view_func,
        provide_automatic_options,
        route_options,
    )
    # Binding compiles the rule: unknown converters and malformed rules raise
    # the same errors they would during the real ``url_map.add``.
    rule_obj.bind(ctx.validation_map)

    if view_func is not None:
        old_func = ctx.claimed_endpoints.get(endpoint)
        if old_func is not None and old_func != view_func:
            raise AssertionError(
                "View function mapping is overwriting an existing"
                f" endpoint function: {endpoint}{chain_suffix(chain)}"
            )
        ctx.claimed_endpoints[endpoint] = view_func

    return PlannedRoute(
        rule=rule,
        endpoint=endpoint,
        view_func=view_func,
        methods=frozenset(rule_obj.methods or ()),
        options=MappingProxyType(
            {k: v for k, v in route_options.items() if k != "endpoint"}
        ),
    )


class _RecordingApp:
    """Recording stand-in for the application passed to plan states.

    The deferred callbacks created by the built-in Blueprint decorators register
    app-scoped hooks, error handlers and template items through this object.
    Their effects are captured on the recorder instead of the real app.  Any
    other attribute access is proxied to the real app so that third-party
    ``record`` callbacks that only read application state keep working.
    """

    def __init__(
        self, real_app: App, ctx: _PlanContext, chain: tuple[str, ...]
    ) -> None:
        self._real_app = real_app
        self._ctx = ctx
        self._chain = chain

        self.before_request_funcs: dict[str | None, list[t.Any]] = defaultdict(list)
        self.after_request_funcs: dict[str | None, list[t.Any]] = defaultdict(list)
        self.teardown_request_funcs: dict[str | None, list[t.Any]] = defaultdict(list)
        self.url_default_functions: dict[str | None, list[t.Any]] = defaultdict(list)
        self.url_value_preprocessors: dict[str | None, list[t.Any]] = defaultdict(list)
        self.template_context_processors: dict[str | None, list[t.Any]] = defaultdict(
            list
        )
        self.error_handler_spec: dict[
            str | None, dict[int | None, dict[type[Exception], t.Any]]
        ] = defaultdict(lambda: defaultdict(dict))
        self.template_filters: dict[str, t.Any] = {}
        self.template_tests: dict[str, t.Any] = {}
        self.template_globals: dict[str, t.Any] = {}

        self.hooks: list[PlannedHook] = []
        self.error_handlers: list[PlannedErrorHandler] = []
        self.template_ops: list[PlannedTemplateOp] = []
        self.raw_routes: list[PlannedRoute] = []

    def add_url_rule(
        self,
        rule: str,
        endpoint: str | None = None,
        view_func: ft.RouteCallable | None = None,
        **options: t.Any,
    ) -> None:
        # A custom record callback may call ``state.app.add_url_rule`` directly
        # instead of ``state.add_url_rule``; such a route is not prefixed by
        # the setup state, matching the real application call.
        if endpoint is None:
            endpoint = _endpoint_from_view_func(view_func)  # type: ignore[arg-type]
        defaults = options.pop("defaults", None)
        route = _plan_route(
            self._ctx,
            self._chain,
            rule=rule,
            endpoint=endpoint,
            view_func=view_func,
            options=options,
            defaults=defaults,
        )
        self.raw_routes.append(route)

    def errorhandler(
        self, code_or_exception: type[Exception] | int
    ) -> t.Callable[[ft.ErrorHandlerCallable], ft.ErrorHandlerCallable]:
        def decorator(f: ft.ErrorHandlerCallable) -> ft.ErrorHandlerCallable:
            exc_class, code = Scaffold._get_exc_class_and_code(code_or_exception)
            self.error_handlers.append(
                PlannedErrorHandler(code_or_exception, exc_class, code, f)
            )
            return f

        return decorator

    def add_template_filter(
        self, f: t.Callable[..., t.Any], name: str | None = None
    ) -> None:
        self.template_ops.append(
            PlannedTemplateOp("filter", name or f.__name__, f)
        )

    def add_template_test(
        self, f: t.Callable[..., t.Any], name: str | None = None
    ) -> None:
        self.template_ops.append(
            PlannedTemplateOp("test", name or f.__name__, f)
        )

    def add_template_global(
        self, f: t.Callable[..., t.Any], name: str | None = None
    ) -> None:
        self.template_ops.append(
            PlannedTemplateOp("global", name or f.__name__, f)
        )

    def __getattr__(self, name: str) -> t.Any:
        return getattr(self._real_app, name)


class _RecordingState(BlueprintSetupState):
    """A setup state that records routes instead of adding them to the app.

    All name/prefix/default resolution is inherited from
    :class:`~flask.sansio.blueprints.BlueprintSetupState`; only the terminal
    ``add_url_rule`` sink is replaced.
    """

    def __init__(
        self,
        blueprint: Blueprint,
        recorder: _RecordingApp,
        options: dict[str, t.Any],
        first_registration: bool,
        ctx: _PlanContext,
        chain: tuple[str, ...],
    ) -> None:
        super().__init__(
            blueprint, t.cast("App", recorder), options, first_registration
        )
        self._plan_ctx = ctx
        self._chain = chain
        self.recorded_routes: list[PlannedRoute] = []

    def add_url_rule(
        self,
        rule: str,
        endpoint: str | None = None,
        view_func: ft.RouteCallable | None = None,
        **options: t.Any,
    ) -> None:
        if self.url_prefix is not None:
            if rule:
                rule = "/".join((self.url_prefix.rstrip("/"), rule.lstrip("/")))
            else:
                rule = self.url_prefix
        options.setdefault("subdomain", self.subdomain)
        if endpoint is None:
            endpoint = _endpoint_from_view_func(view_func)  # type: ignore[arg-type]
        defaults: t.Mapping[str, t.Any] = self.url_defaults
        if "defaults" in options:
            defaults = dict(defaults, **options.pop("defaults"))

        final_endpoint = f"{self.name_prefix}.{self.name}.{endpoint}".lstrip(".")
        route = _plan_route(
            self._plan_ctx,
            self._chain,
            rule=rule,
            endpoint=final_endpoint,
            view_func=view_func,
            options=options,
            defaults=defaults,
        )
        self.recorded_routes.append(route)


def build_registration_plan(
    app: App, root: Blueprint, options: dict[str, t.Any]
) -> RegistrationPlan:
    """Resolve the entire ``root`` tree into an immutable, validated plan.

    Raises the same exception types the live traversal would (``ValueError``
    for blueprint name conflicts and invalid error codes/rules,
    ``AssertionError`` for endpoint overwrites) but before any application
    state is modified.  Messages carry the complete Blueprint chain.
    """
    ctx = _PlanContext(app)
    nodes: list[PlannedNode] = []
    seen_objects: set[Blueprint] = set()

    def walk(
        blueprint: Blueprint, node_options: dict[str, t.Any], chain: tuple[str, ...]
    ) -> None:
        name_prefix = node_options.get("name_prefix", "")
        self_name = node_options.get("name", blueprint.name)
        name = f"{name_prefix}.{self_name}".lstrip(".")
        node_chain = chain + (self_name,)

        # Name conflict check, identical to Blueprint.register.  The claimed
        # map is seeded with the current app blueprints and extended with the
        # names this plan will commit, matching the live mutation order.
        if name in ctx.claimed_names:
            existing = ctx.claimed_names[name]
            bp_desc = "this" if existing is blueprint else "a different"
            existing_at = f" '{name}'" if self_name != name else ""
            message = (
                f"The name '{self_name}' is already registered for"
                f" {bp_desc} blueprint{existing_at}."
                " Use 'name=' to provide a unique name."
            )
            raise ValueError(f"{message}{chain_suffix(node_chain)}")
        ctx.claimed_names[name] = blueprint

        first_registration = (
            not any(existing is blueprint for existing in app.blueprints.values())
            and blueprint not in seen_objects
        )
        seen_objects.add(blueprint)

        recorder = _RecordingApp(app, ctx, node_chain)
        state = _RecordingState(
            blueprint, recorder, node_options, first_registration, ctx, node_chain
        )

        # The implicit static route is added before deferred functions in
        # Blueprint.register.
        if blueprint.has_static_folder:
            state.add_url_rule(
                f"{blueprint.static_url_path}/<path:filename>",
                view_func=blueprint.send_static_file,  # type: ignore[attr-defined]
                endpoint="static",
            )

        for deferred in blueprint.deferred_functions:
            deferred(state)

        routes = tuple(state.recorded_routes) + tuple(recorder.raw_routes)

        hooks: list[PlannedHook] = []
        for kind, attr in (
            ("before_request", "before_request_funcs"),
            ("after_request", "after_request_funcs"),
            ("teardown_request", "teardown_request_funcs"),
            ("url_defaults", "url_default_functions"),
            ("url_value_preprocessor", "url_value_preprocessors"),
            ("context_processor", "template_context_processors"),
        ):
            for scope, funcs in getattr(recorder, attr).items():
                hooks.extend(PlannedHook(kind, scope, func) for func in funcs)

        nodes.append(
            PlannedNode(
                blueprint=blueprint,
                chain=node_chain,
                name=name,
                options=MappingProxyType(dict(node_options)),
                url_prefix=state.url_prefix,
                subdomain=state.subdomain,
                first_registration=first_registration,
                routes=routes,
                hooks=tuple(hooks),
                error_handlers=tuple(recorder.error_handlers),
                template_ops=tuple(recorder.template_ops),
            )
        )

        for child, child_options in blueprint._blueprints:
            resolved = _resolve_nested_options(
                state.url_prefix, state.subdomain, child, child_options
            )
            resolved["name_prefix"] = name
            walk(child, resolved, node_chain)

    walk(root, dict(options), ())

    return RegistrationPlan(
        root=root,
        options=MappingProxyType(dict(options)),
        nodes=tuple(nodes),
    )


class _RegistrationTransaction:
    """Journal the application state changed by a registration commit.

    Snapshots are shallow structural copies: container structure is copied but
    registered callable objects keep their identity.  :meth:`rollback`
    restores every registry the base registration driver mutates, including
    URL rules inside Werkzeug's state-machine matcher.
    """

    def __init__(self, app: App, plan: RegistrationPlan) -> None:
        self.app = app
        self.plan = plan
        self._rolled_back = False
        self._blueprints_snapshot: dict[str, Blueprint] = {}
        self._view_functions_snapshot: dict[str, t.Callable[..., t.Any]] = {}
        self._registry_snapshots: dict[str, t.Any] = {}
        # Rule defines value equality and is unhashable, so track the rules
        # present before the commit by object identity.
        self._url_rules_before_ids: set[int] = set()
        self._app_cli_commands: dict[str, t.Any] = {}
        self._bp_state: list[tuple[Blueprint, bool, str | None]] = []
        self._jinja_existed = False
        self._jinja_snapshot: _JinjaSnapshot = None

    def begin(self) -> None:
        app = self.app

        self._blueprints_snapshot = dict(app.blueprints)
        self._view_functions_snapshot = dict(app.view_functions)

        for attr in _HOOK_LIST_REGISTRIES:
            registry = getattr(app, attr)
            self._registry_snapshots[attr] = {
                key: list(values) for key, values in registry.items()
            }

        error_spec = app.error_handler_spec
        self._registry_snapshots["error_handler_spec"] = {
            scope: {code: dict(handlers) for code, handlers in codes.items()}
            for scope, codes in error_spec.items()
        }

        self._url_rules_before_ids = {
            id(rule) for rule in app.url_map.iter_rules()
        }
        self._app_cli_commands = dict(app.cli.commands)

        self._jinja_existed = "jinja_env" in app.__dict__
        if self._jinja_existed:
            env = app.jinja_env
            self._jinja_snapshot = (
                dict(env.filters),
                dict(env.tests),
                dict(env.globals),
            )

        for node in self.plan.nodes:
            bp = node.blueprint
            self._bp_state.append(
                (bp, bp._got_registered_once, bp.cli.name)
            )

    def rollback(self) -> None:
        if self._rolled_back:
            return
        self._rolled_back = True

        app = self.app

        app.blueprints.clear()
        app.blueprints.update(self._blueprints_snapshot)

        app.view_functions.clear()
        app.view_functions.update(self._view_functions_snapshot)

        for attr, snapshot in self._registry_snapshots.items():
            registry = getattr(app, attr)
            registry.clear()
            if attr == "error_handler_spec":
                for scope, codes in snapshot.items():
                    registry[scope] = defaultdict(
                        dict,
                        {code: dict(handlers) for code, handlers in codes.items()},
                    )
            else:
                for key, values in snapshot.items():
                    registry[key] = list(values)

        self._rollback_url_map()

        app.cli.commands.clear()
        app.cli.commands.update(self._app_cli_commands)

        for bp, registered_once, cli_name in self._bp_state:
            bp._got_registered_once = registered_once
            bp.cli.name = cli_name

        if self._jinja_existed and self._jinja_snapshot is not None:
            env = app.jinja_env
            filters, tests, globals_ = self._jinja_snapshot
            env.filters.clear()
            env.filters.update(filters)
            env.tests.clear()
            env.tests.update(tests)
            env.globals.clear()
            env.globals.update(globals_)
        else:
            # The jinja environment may have been created by a template
            # registration callback; drop it so a later request rebuilds it
            # from the restored state.
            app.__dict__.pop("jinja_env", None)

    def _rollback_url_map(self) -> None:
        url_map = self.app.url_map
        added = [
            rule
            for rule in url_map.iter_rules()
            if id(rule) not in self._url_rules_before_ids
        ]
        if not added:
            url_map._remap = True
            return

        added_ids = {id(rule) for rule in added}

        for rule in added:
            endpoint_rules = url_map._rules_by_endpoint.get(rule.endpoint)
            if endpoint_rules is not None:
                # Remove by identity: Rule.__eq__ compares parsed traces, so
                # list.remove could match a different but similarly shaped rule.
                for index, existing in enumerate(endpoint_rules):
                    if existing is rule:
                        del endpoint_rules[index]
                        break
                if not endpoint_rules:
                    del url_map._rules_by_endpoint[rule.endpoint]

        # Remove the rules from the Werkzeug state-machine matcher.  A rule is
        # attached to exactly one terminal State, but walk the whole graph so
        # the removal does not depend on how the rule parts are traversed.
        matcher = getattr(url_map, "_matcher", None)
        if matcher is not None:
            seen_states: set[int] = set()
            stack: list[t.Any] = [matcher._root]
            while stack:
                state = stack.pop()
                if id(state) in seen_states:
                    continue
                seen_states.add(id(state))
                state.rules = [
                    rule for rule in state.rules if id(rule) not in added_ids
                ]
                stack.extend(state.static.values())
                stack.extend(new_state for _, new_state in state.dynamic)

        url_map._remap = True


def register_blueprint_atomic(
    app: App, blueprint: Blueprint, options: dict[str, t.Any]
) -> None:
    """Register a Blueprint tree with plan validation and rollback.

    The plan is fully resolved and validated before the real registration
    driver runs.  The commit is journaled; any failure rolls the application
    and every touched blueprint object back to their pre-call state.
    """
    plan = build_registration_plan(app, blueprint, options)

    transaction = _RegistrationTransaction(app, plan)
    transaction.begin()
    try:
        blueprint.register(app, options)
    except BaseException as exc:  # noqa: BLE001 - rollback then re-raise
        transaction.rollback()
        chain = getattr(exc, "_flask_blueprint_chain", None)
        if isinstance(chain, tuple) and chain:
            append_chain_to_exception(exc, chain)
        raise
