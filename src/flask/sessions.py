from __future__ import annotations

import collections.abc as c
import hashlib
import logging
import typing as t
from collections.abc import MutableMapping
from datetime import datetime
from datetime import UTC

from itsdangerous import BadData
from itsdangerous import BadSignature
from itsdangerous import SignatureExpired
from itsdangerous import URLSafeTimedSerializer
from werkzeug.datastructures import CallbackDict

from .json.tag import JSONTag
from .json.tag import TaggedJSONSerializer

if t.TYPE_CHECKING:  # pragma: no cover
    import typing_extensions as te

    from .app import Flask
    from .wrappers import Request
    from .wrappers import Response

logger = logging.getLogger("flask.sessions")


class SessionMixin(MutableMapping[str, t.Any]):
    """Expands a basic dictionary with session attributes."""

    @property
    def permanent(self) -> bool:
        """This reflects the ``'_permanent'`` key in the dict."""
        return self.get("_permanent", False)  # type: ignore[no-any-return]

    @permanent.setter
    def permanent(self, value: bool) -> None:
        self["_permanent"] = bool(value)

    #: Some implementations can detect whether a session is newly
    #: created, but that is not guaranteed. Use with caution. The mixin
    # default is hard-coded ``False``.
    new = False

    #: Some implementations can detect changes to the session and set
    #: this when that happens. The mixin default is hard coded to
    #: ``True``.
    modified = True

    accessed = False
    """Indicates if the session was accessed, even if it was not modified. This
    is set when the session object is accessed through the request context,
    including the global :data:`.session` proxy. A ``Vary: cookie`` header will
    be added if this is ``True``.

    .. versionchanged:: 3.1.3
        This is tracked by the request context.
    """


class SecureCookieSession(CallbackDict[str, t.Any], SessionMixin):
    """Base class for sessions based on signed cookies.

    This session backend will set the :attr:`modified` and
    :attr:`accessed` attributes. It cannot reliably track whether a
    session is new (vs. empty), so :attr:`new` remains hard coded to
    ``False``.
    """

    #: When data is changed, this is set to ``True``. Only the session
    #: dictionary itself is tracked; if the session contains mutable
    #: data (for example a nested dict) then this must be set to
    #: ``True`` manually when modifying that data. The session cookie
    #: will only be written to the response if this is ``True``.
    modified = False

    def __init__(
        self,
        initial: c.Mapping[str, t.Any] | None = None,
    ) -> None:
        def on_update(self: te.Self) -> None:
            self.modified = True

        super().__init__(initial, on_update)


class NullSession(SecureCookieSession):
    """Class used to generate nicer error messages if sessions are not
    available.  Will still allow read-only access to the empty session
    but fail on setting.
    """

    def _fail(self, *args: t.Any, **kwargs: t.Any) -> t.NoReturn:
        raise RuntimeError(
            "The session is unavailable because no secret "
            "key was set.  Set the secret_key on the "
            "application to something unique and secret."
        )

    __setitem__ = __delitem__ = clear = pop = popitem = update = setdefault = _fail
    del _fail


class SessionInterface:
    """The basic interface you have to implement in order to replace the
    default session interface which uses werkzeug's securecookie
    implementation.  The only methods you have to implement are
    :meth:`open_session` and :meth:`save_session`, the others have
    useful defaults which you don't need to change.

    The session object returned by the :meth:`open_session` method has to
    provide a dictionary like interface plus the properties and methods
    from the :class:`SessionMixin`.  We recommend just subclassing a dict
    and adding that mixin::

        class Session(dict, SessionMixin):
            pass

    If :meth:`open_session` returns ``None`` Flask will call into
    :meth:`make_null_session` to create a session that acts as replacement
    if the session support cannot work because some requirement is not
    fulfilled.  The default :class:`NullSession` class that is created
    will complain that the secret key was not set.

    To replace the session interface on an application all you have to do
    is to assign :attr:`flask.Flask.session_interface`::

        app = Flask(__name__)
        app.session_interface = MySessionInterface()

    Multiple requests with the same session may be sent and handled
    concurrently. When implementing a new session interface, consider
    whether reads or writes to the backing store must be synchronized.
    There is no guarantee on the order in which the session for each
    request is opened or saved, it will occur in the order that requests
    begin and end processing.

    .. versionadded:: 0.8
    """

    #: :meth:`make_null_session` will look here for the class that should
    #: be created when a null session is requested.  Likewise the
    #: :meth:`is_null_session` method will perform a typecheck against
    #: this type.
    null_session_class = NullSession

    #: A flag that indicates if the session interface is pickle based.
    #: This can be used by Flask extensions to make a decision in regards
    #: to how to deal with the session object.
    #:
    #: .. versionadded:: 0.10
    pickle_based = False

    def make_null_session(self, app: Flask) -> NullSession:
        """Creates a null session which acts as a replacement object if the
        real session support could not be loaded due to a configuration
        error.  This mainly aids the user experience because the job of the
        null session is to still support lookup without complaining but
        modifications are answered with a helpful error message of what
        failed.

        This creates an instance of :attr:`null_session_class` by default.
        """
        return self.null_session_class()

    def is_null_session(self, obj: object) -> bool:
        """Checks if a given object is a null session.  Null sessions are
        not asked to be saved.

        This checks if the object is an instance of :attr:`null_session_class`
        by default.
        """
        return isinstance(obj, self.null_session_class)

    def get_cookie_name(self, app: Flask) -> str:
        """The name of the session cookie. Uses``app.config["SESSION_COOKIE_NAME"]``."""
        return app.config["SESSION_COOKIE_NAME"]  # type: ignore[no-any-return]

    def get_cookie_domain(self, app: Flask) -> str | None:
        """The value of the ``Domain`` parameter on the session cookie. If not set,
        browsers will only send the cookie to the exact domain it was set from.
        Otherwise, they will send it to any subdomain of the given value as well.

        Uses the :data:`SESSION_COOKIE_DOMAIN` config.

        .. versionchanged:: 2.3
            Not set by default, does not fall back to ``SERVER_NAME``.
        """
        return app.config["SESSION_COOKIE_DOMAIN"]  # type: ignore[no-any-return]

    def get_cookie_path(self, app: Flask) -> str:
        """Returns the path for which the cookie should be valid.  The
        default implementation uses the value from the ``SESSION_COOKIE_PATH``
        config var if it's set, and falls back to ``APPLICATION_ROOT`` or
        uses ``/`` if it's ``None``.
        """
        return app.config["SESSION_COOKIE_PATH"] or app.config["APPLICATION_ROOT"]  # type: ignore[no-any-return]

    def get_cookie_httponly(self, app: Flask) -> bool:
        """Returns True if the session cookie should be httponly.  This
        currently just returns the value of the ``SESSION_COOKIE_HTTPONLY``
        config var.
        """
        return app.config["SESSION_COOKIE_HTTPONLY"]  # type: ignore[no-any-return]

    def get_cookie_secure(self, app: Flask) -> bool:
        """Returns True if the cookie should be secure.  This currently
        just returns the value of the ``SESSION_COOKIE_SECURE`` setting.
        """
        return app.config["SESSION_COOKIE_SECURE"]  # type: ignore[no-any-return]

    def get_cookie_samesite(self, app: Flask) -> str | None:
        """Return ``'Strict'`` or ``'Lax'`` if the cookie should use the
        ``SameSite`` attribute. This currently just returns the value of
        the :data:`SESSION_COOKIE_SAMESITE` setting.
        """
        return app.config["SESSION_COOKIE_SAMESITE"]  # type: ignore[no-any-return]

    def get_cookie_partitioned(self, app: Flask) -> bool:
        """Returns True if the cookie should be partitioned. By default, uses
        the value of :data:`SESSION_COOKIE_PARTITIONED`.

        .. versionadded:: 3.1
        """
        return app.config["SESSION_COOKIE_PARTITIONED"]  # type: ignore[no-any-return]

    def get_expiration_time(self, app: Flask, session: SessionMixin) -> datetime | None:
        """A helper method that returns an expiration date for the session
        or ``None`` if the session is linked to the browser session.  The
        default implementation returns now + the permanent session
        lifetime configured on the application.
        """
        if session.permanent:
            return datetime.now(UTC) + app.permanent_session_lifetime
        return None

    def should_set_cookie(self, app: Flask, session: SessionMixin) -> bool:
        """Used by session backends to determine if a ``Set-Cookie`` header
        should be set for this session cookie for this response. If the session
        has been modified, the cookie is set. If the session is permanent and
        the ``SESSION_REFRESH_EACH_REQUEST`` config is true, the cookie is
        always set.

        This check is usually skipped if the session was deleted.

        .. versionadded:: 0.11
        """

        return session.modified or (
            session.permanent and app.config["SESSION_REFRESH_EACH_REQUEST"]
        )

    def open_session(self, app: Flask, request: Request) -> SessionMixin | None:
        """This is called at the beginning of each request, after
        pushing the request context, before matching the URL.

        This must return an object which implements a dictionary-like
        interface as well as the :class:`SessionMixin` interface.

        This will return ``None`` to indicate that loading failed in
        some way that is not immediately an error. The request
        context will fall back to using :meth:`make_null_session`
        in this case.
        """
        raise NotImplementedError()

    def save_session(
        self, app: Flask, session: SessionMixin, response: Response
    ) -> None:
        """This is called at the end of each request, after generating
        a response, before removing the request context. It is skipped
        if :meth:`is_null_session` returns ``True``.
        """
        raise NotImplementedError()


session_json_serializer = TaggedJSONSerializer()


def _lazy_sha1(string: bytes = b"") -> t.Any:
    """Don't access ``hashlib.sha1`` until runtime. FIPS builds may not include
    SHA-1, in which case the import and use as a default would fail before the
    developer can configure something else.
    """
    return hashlib.sha1(string)


# ---------------------------------------------------------------------------
# Versioned, tagged session cookie format and phased migration
# ---------------------------------------------------------------------------

#: Write the legacy wire format: a signed payload containing the bare session
#: dict produced by :class:`TaggedJSONSerializer`. This is the format used by
#: older Flask releases and remains fully supported for reading and writing
#: (for example when rolling the format back at runtime).
SESSION_COOKIE_FORMAT_LEGACY = "legacy"

#: Write the new tagged format: the session dict is wrapped in a signed,
#: versioned :class:`SessionCookieEnvelope` (tag key ``" sv"``).
SESSION_COOKIE_FORMAT_TAGGED = "tagged"

#: Read either wire format. Cookies using the legacy format are migrated to
#: the tagged format on the next response that writes a cookie.
SESSION_COOKIE_FORMAT_AUTO = "auto"

#: Config key that selects the write format. It is resolved for every request,
#: so changing it rolls the format forward or back without restarting the
#: process.
SESSION_COOKIE_FORMAT_CONFIG = "SESSION_COOKIE_FORMAT"

#: Config key that disables the session cookie transport. When false the
#: interface neither reads nor writes the cookie and does not persist session
#: data through any other channel.
SESSION_COOKIE_ENABLED_CONFIG = "SESSION_COOKIE_ENABLED"

#: Tag key (inside the tagged JSON payload) marking the versioned envelope.
#: The leading space follows the convention used by the built-in tags.
SESSION_ENVELOPE_TAG_KEY = " sv"

#: Version of the tagged envelope emitted by this release. The unversioned
#: legacy cookie is recognised by the absence of an envelope rather than by a
#: version number.
SESSION_ENVELOPE_VERSION = 1

#: Envelope versions this build can interpret safely. Anything else is an
#: unknown version and degrades to an empty session instead of being
#: partially decoded.
SUPPORTED_SESSION_ENVELOPE_VERSIONS = frozenset({SESSION_ENVELOPE_VERSION})

#: Read-result statuses.
SESSION_READ_EMPTY = "empty"
SESSION_READ_LOADED = "loaded"
SESSION_READ_DEGRADED = "degraded"

#: Stable, machine-readable degradation reasons. They are safe to log because
#: they never contain the cookie value, signature or secret key.
REASON_BAD_SIGNATURE = "bad_signature"
REASON_EXPIRED = "expired"
REASON_UNKNOWN_VERSION = "unknown_version"
REASON_MALFORMED = "malformed"
REASON_INVALID_DATA = "invalid_data"
REASON_UNSUPPORTED_PAYLOAD = "unsupported_payload"
REASON_TRANSPORT_DISABLED = "transport_disabled"

#: Client- and log-safe messages for each degradation reason.
_SAFE_DEGRADED_MESSAGES: dict[str, str] = {
    REASON_BAD_SIGNATURE: (
        "The session cookie signature could not be verified. "
        "Starting with an empty session."
    ),
    REASON_EXPIRED: "The session cookie has expired. Starting with an empty session.",
    REASON_UNKNOWN_VERSION: (
        "The session cookie uses a format version this application does not "
        "support. Starting with an empty session."
    ),
    REASON_MALFORMED: (
        "The session cookie payload could not be read. Starting with an empty session."
    ),
    REASON_INVALID_DATA: (
        "The session cookie payload has an unsupported structure. "
        "Starting with an empty session."
    ),
    REASON_UNSUPPORTED_PAYLOAD: (
        "The session cookie payload is not a valid session. "
        "Starting with an empty session."
    ),
}

#: Safe message used when serialization or header commitment fails. It never
#: includes the session data, cookie value or secret key.
SAFE_SESSION_WRITE_ERROR = (
    "The session could not be committed to the response cookie; "
    "the previous cookie value was left unchanged."
)


class SessionCookieEnvelope:
    """Versioned container wrapping the session data in the tagged cookie.

    The envelope is serialized through :class:`TaggedJSONSerializer` with the
    :class:`TagSessionCookieEnvelope` tag and then signed by itsdangerous, so
    the version marker is authenticated. The ``version`` allows a reader to
    reject a format it does not understand instead of misinterpreting data.
    """

    __slots__ = ("version", "data")

    def __init__(self, version: int, data: dict[str, t.Any]) -> None:
        self.version = version
        self.data = data


class TagSessionCookieEnvelope(JSONTag):
    """Tag a :class:`SessionCookieEnvelope` as ``{" sv": {"v": n, "d": ...}}``."""

    __slots__ = ()

    key = SESSION_ENVELOPE_TAG_KEY

    def check(self, value: t.Any) -> bool:
        return isinstance(value, SessionCookieEnvelope)

    def to_json(self, value: SessionCookieEnvelope) -> dict[str, t.Any]:
        return {"v": value.version, "d": self.serializer.tag(value.data)}

    def to_python(self, value: dict[str, t.Any]) -> SessionCookieEnvelope:
        return SessionCookieEnvelope(value["v"], value["d"])


# Register the envelope tag on the session serializer used by the default
# interface. This only affects ``SessionCookieEnvelope`` instances; ordinary
# session dicts keep using the built-in tags.
session_json_serializer.register(TagSessionCookieEnvelope)


class SessionCookieError(Exception):
    """Base class for safe session cookie pipeline failures.

    Messages are generated by Flask and never contain the secret key or the
    raw cookie value. The original exception, if any, is chained for server
    logs only.
    """


class SessionCookieEncodeError(SessionCookieError):
    """The session data could not be serialized and validated as a cookie."""


class SessionCookieCommitError(SessionCookieError):
    """The serialized cookie could not be committed to the response headers."""


class SessionCookieRead:
    """The result of the read phase.

    :param status: One of :data:`SESSION_READ_EMPTY`,
        :data:`SESSION_READ_LOADED` or :data:`SESSION_READ_DEGRADED`.
    :param format: ``"legacy"`` or ``"tagged"`` when loaded.
    :param version: The envelope version when a tagged cookie was read.
    :param data: The validated session mapping when loaded.
    :param reason: A stable degradation code when degraded.
    :param message: A safe, human-readable degradation message.
    """

    __slots__ = ("status", "format", "version", "data", "reason", "message")

    def __init__(
        self,
        *,
        status: str,
        format: str | None = None,
        version: int | None = None,
        data: dict[str, t.Any] | None = None,
        reason: str | None = None,
        message: str | None = None,
    ) -> None:
        self.status = status
        self.format = format
        self.version = version
        self.data = data if data is not None else {}
        self.reason = reason
        self.message = message

    @classmethod
    def empty(cls) -> SessionCookieRead:
        """No cookie was present."""
        return cls(status=SESSION_READ_EMPTY)

    @classmethod
    def loaded(
        cls, format: str, version: int | None, data: dict[str, t.Any]
    ) -> SessionCookieRead:
        """A cookie was verified and identified as ``format``."""
        return cls(
            status=SESSION_READ_LOADED, format=format, version=version, data=data
        )

    @classmethod
    def degraded(cls, reason: str, *, version: int | None = None) -> SessionCookieRead:
        """The cookie could not be safely used; the session falls back to empty."""
        return cls(
            status=SESSION_READ_DEGRADED,
            reason=reason,
            version=version,
            message=_SAFE_DEGRADED_MESSAGES.get(
                reason,
                "The session cookie could not be read. Starting with an empty session.",
            ),
        )

    @property
    def ok(self) -> bool:
        """True when a usable session was loaded from the cookie."""
        return self.status == SESSION_READ_LOADED

    def __repr__(self) -> str:
        return (
            f"<SessionCookieRead status={self.status!r} format={self.format!r} "
            f"version={self.version!r} reason={self.reason!r}>"
        )


class SessionCookieState:
    """Per-request bookkeeping for the read/migrate/write pipeline.

    An instance is attached to the :class:`SecureCookieSession` opened for a
    request. The :attr:`committed` flag is only set after the new cookie value
    has been serialized, validated and accepted by the response headers. If
    the write fails, the in-memory session never claims that the browser
    baseline was replaced, and the previous cookie remains the client's
    authoritative value.
    """

    __slots__ = (
        "transport_enabled",
        "source_format",
        "source_version",
        "degraded_reason",
        "write_format",
        "write_version",
        "committed",
        "deleted",
    )

    def __init__(self, *, transport_enabled: bool = True) -> None:
        self.transport_enabled = transport_enabled
        self.source_format: str | None = None
        self.source_version: int | None = None
        self.degraded_reason: str | None = None
        self.write_format: str | None = None
        self.write_version: int | None = None
        self.committed = False
        self.deleted = False

    def mark_loaded(self, format: str, version: int | None) -> None:
        self.source_format = format
        self.source_version = version

    def mark_degraded(self, reason: str) -> None:
        self.degraded_reason = reason

    def mark_committed(self, format: str, version: int | None) -> None:
        """Record that the new value is now the committed browser baseline."""
        self.write_format = format
        self.write_version = version
        self.committed = True

    def mark_deleted(self) -> None:
        """Record that the cookie deletion was committed."""
        self.deleted = True
        self.committed = True

    def __repr__(self) -> str:
        return (
            f"<SessionCookieState source={self.source_format!r} "
            f"degraded={self.degraded_reason!r} committed={self.committed} "
            f"write_format={self.write_format!r}>"
        )


class SessionCookieCodec:
    """Phased codec for the signed session cookie.

    It separates the pipeline into explicit phases that the
    :class:`SecureCookieSessionInterface` orchestrates:

    1. :meth:`read` verifies the signature/age and identifies the wire
       format (legacy bare dict or versioned tagged envelope).
    2. :meth:`migrate` validates the decoded data and returns an owned plain
       dict. Conversion to the new wire format happens only in the write
       phase, so an unsafe conversion cannot produce a half-migrated session.
    3. :meth:`encode` serializes the session to the requested format and
       :meth:`verify` round-trips the result before it is committed.

    The codec wraps an :class:`itsdangerous.URLSafeTimedSerializer`, so
    signing, secret-key fallbacks and age validation behave exactly as in
    older Flask releases.
    """

    def __init__(self, serializer: URLSafeTimedSerializer) -> None:
        self.serializer = serializer

    # -- Phase 1: read, verify and identify --------------------------------

    def read(self, raw: str | None, max_age: int) -> SessionCookieRead:
        """Verify ``raw`` and classify its payload.

        Every failure at this boundary becomes a degraded read (safe empty
        session) rather than an exception, including bad signatures,
        expired cookies, unknown versions and malformed payloads.
        """
        if not raw:
            return SessionCookieRead.empty()

        try:
            payload = self.serializer.loads(raw, max_age=max_age)
        except SignatureExpired:
            # The signature was valid but the cookie is older than max_age.
            return SessionCookieRead.degraded(REASON_EXPIRED)
        except BadSignature:
            # Covers tampering, a wrong/rotated-away key and malformed tokens.
            return SessionCookieRead.degraded(REASON_BAD_SIGNATURE)
        except BadData:
            return SessionCookieRead.degraded(REASON_MALFORMED)
        except (ValueError, TypeError, KeyError, UnicodeError, AttributeError):
            # The signature verified but the tagged payload cannot be decoded
            # (for example a serializer mismatch or a corrupt tag).
            return SessionCookieRead.degraded(REASON_MALFORMED)
        except Exception as exc:  # noqa: BLE001 - cookie boundary must never 500
            # Last-resort safe degradation. Only the exception type is used;
            # its message may quote cookie material and is not propagated.
            logger.warning(
                "Session cookie read failed with %s; using an empty session.",
                type(exc).__name__,
            )
            return SessionCookieRead.degraded(REASON_MALFORMED)

        return self.identify(payload)

    def identify(self, payload: t.Any) -> SessionCookieRead:
        """Classify a verified payload as legacy, tagged or unusable."""
        if isinstance(payload, SessionCookieEnvelope):
            if payload.version not in SUPPORTED_SESSION_ENVELOPE_VERSIONS:
                return SessionCookieRead.degraded(
                    REASON_UNKNOWN_VERSION, version=payload.version
                )
            if not isinstance(payload.data, dict):
                return SessionCookieRead.degraded(
                    REASON_INVALID_DATA, version=payload.version
                )
            return SessionCookieRead.loaded(
                SESSION_COOKIE_FORMAT_TAGGED, payload.version, payload.data
            )

        if isinstance(payload, dict):
            # Tolerate an envelope whose tag was not registered on the inner
            # serializer: the payload still carries the stable marker shape.
            coerced = self._coerce_envelope_dict(payload)
            if coerced is not None:
                version, data = coerced
                if version not in SUPPORTED_SESSION_ENVELOPE_VERSIONS:
                    return SessionCookieRead.degraded(
                        REASON_UNKNOWN_VERSION, version=version
                    )
                if not isinstance(data, dict):
                    return SessionCookieRead.degraded(
                        REASON_INVALID_DATA, version=version
                    )
                return SessionCookieRead.loaded(
                    SESSION_COOKIE_FORMAT_TAGGED, version, data
                )
            return SessionCookieRead.loaded(SESSION_COOKIE_FORMAT_LEGACY, None, payload)

        return SessionCookieRead.degraded(REASON_UNSUPPORTED_PAYLOAD)

    @staticmethod
    def _coerce_envelope_dict(
        payload: dict[str, t.Any],
    ) -> tuple[int, dict[str, t.Any]] | None:
        """Recognise the raw marker shape ``{" sv": {"v": n, "d": {...}}}``."""
        if len(payload) != 1 or SESSION_ENVELOPE_TAG_KEY not in payload:
            return None
        inner = payload[SESSION_ENVELOPE_TAG_KEY]
        if not isinstance(inner, dict) or "v" not in inner or "d" not in inner:
            return None
        return inner["v"], inner["d"]

    # -- Phase 2: migrate and validate -------------------------------------

    def migrate(self, read: SessionCookieRead) -> dict[str, t.Any]:
        """Return an owned, plain session dict for a loaded read.

        Both wire formats already yield fully untagged Python data. The
        migration step therefore performs strict structural validation and a
        defensive copy; the legacy-to-tagged conversion is deferred to
        :meth:`encode` so it only happens against the final request data and
        only after the write phase can succeed.
        """
        if read.status != SESSION_READ_LOADED:
            return {}

        data = read.data
        if not isinstance(data, dict):
            raise SessionCookieError("Session cookie data is not a mapping.")

        return dict(data)

    # -- Phase 3: serialize and validate the write value --------------------

    def encode(
        self, data: t.Mapping[str, t.Any], format: str
    ) -> tuple[str, int | None]:
        """Serialize ``data`` to a signed cookie value for ``format``.

        This is a pure transformation: it does not touch the response or any
        session state.
        """
        plain = dict(data)

        if format == SESSION_COOKIE_FORMAT_LEGACY:
            return self.serializer.dumps(plain), None

        if format == SESSION_COOKIE_FORMAT_TAGGED:
            envelope = SessionCookieEnvelope(SESSION_ENVELOPE_VERSION, plain)
            return self.serializer.dumps(envelope), SESSION_ENVELOPE_VERSION

        raise SessionCookieError(f"Unknown session cookie format {format!r}.")

    def verify(self, value: str, format: str) -> None:
        """Round-trip ``value`` to prove the serialized cookie is complete.

        Re-decoding also re-verifies the signature. Raises
        :class:`SessionCookieEncodeError` if the produced value cannot be
        read back in the expected format.
        """
        try:
            payload = self.serializer.loads(value)
        except BadData as e:
            raise SessionCookieEncodeError(SAFE_SESSION_WRITE_ERROR) from e

        if format == SESSION_COOKIE_FORMAT_TAGGED:
            if isinstance(payload, SessionCookieEnvelope):
                version, data = payload.version, payload.data
            elif isinstance(payload, dict):
                coerced = self._coerce_envelope_dict(payload)
                if coerced is None:
                    raise SessionCookieEncodeError(SAFE_SESSION_WRITE_ERROR)
                version, data = coerced
            else:
                raise SessionCookieEncodeError(SAFE_SESSION_WRITE_ERROR)

            if version != SESSION_ENVELOPE_VERSION or not isinstance(data, dict):
                raise SessionCookieEncodeError(SAFE_SESSION_WRITE_ERROR)

        elif format == SESSION_COOKIE_FORMAT_LEGACY:
            if not isinstance(payload, dict):
                raise SessionCookieEncodeError(SAFE_SESSION_WRITE_ERROR)

        else:  # pragma: no cover - guarded by format resolution
            raise SessionCookieError(f"Unknown session cookie format {format!r}.")


class SecureCookieSessionInterface(SessionInterface):
    """The default session interface that stores sessions in signed cookies
    through the :mod:`itsdangerous` module.
    """

    #: the salt that should be applied on top of the secret key for the
    #: signing of cookie based sessions.
    salt = "cookie-session"
    #: the hash function to use for the signature.  The default is sha1
    digest_method = staticmethod(_lazy_sha1)
    #: the name of the itsdangerous supported key derivation.  The default
    #: is hmac.
    key_derivation = "hmac"
    #: A python serializer for the payload.  The default is a compact
    #: JSON derived serializer with support for some extra Python types
    #: such as datetime objects or tuples.
    serializer = session_json_serializer
    session_class = SecureCookieSession

    def get_signing_serializer(self, app: Flask) -> URLSafeTimedSerializer | None:
        if not app.secret_key:
            return None

        keys: list[str | bytes] = []

        if fallbacks := app.config["SECRET_KEY_FALLBACKS"]:
            keys.extend(fallbacks)

        keys.append(app.secret_key)  # itsdangerous expects current key at top
        return URLSafeTimedSerializer(
            keys,  # type: ignore[arg-type]
            salt=self.salt,
            serializer=self.serializer,
            signer_kwargs={
                "key_derivation": self.key_derivation,
                "digest_method": self.digest_method,
            },
        )

    def build_session_codec(self, app: Flask) -> SessionCookieCodec | None:
        """Build the phased codec around the configured signing serializer.

        Returns ``None`` when no secret key is configured, in which case the
        request context installs a :class:`NullSession`.
        """
        serializer = self.get_signing_serializer(app)

        if serializer is None:
            return None

        return SessionCookieCodec(serializer)

    def is_cookie_enabled(self, app: Flask) -> bool:
        """Return whether the session cookie transport is active.

        The transport is disabled by ``SESSION_COOKIE_ENABLED = False`` or by
        configuring an empty :data:`SESSION_COOKIE_NAME`. When disabled, the
        interface never reads the incoming cookie and never writes a cookie
        or any other persisted session state.
        """
        if app.config.get(SESSION_COOKIE_ENABLED_CONFIG, True) is False:
            return False

        return bool(self.get_cookie_name(app))

    def get_cookie_format(self, app: Flask) -> str:
        """Resolve :data:`SESSION_COOKIE_FORMAT` to a canonical read/write mode.

        ``"auto"`` (the default) reads both formats and writes the tagged
        format, migrating legacy cookies on their next write. ``"legacy"``
        writes the old wire format and is the runtime rollback path; it is
        resolved per request so changing the config does not require a
        restart. ``"tagged"`` writes only the new envelope format.
        """
        value = app.config.get(SESSION_COOKIE_FORMAT_CONFIG, SESSION_COOKIE_FORMAT_AUTO)

        if not isinstance(value, str):
            raise ValueError(
                f"{SESSION_COOKIE_FORMAT_CONFIG} must be a string: "
                "'auto', 'legacy', or 'tagged'."
            )

        aliases = {
            "auto": SESSION_COOKIE_FORMAT_AUTO,
            "migrate": SESSION_COOKIE_FORMAT_AUTO,
            "legacy": SESSION_COOKIE_FORMAT_LEGACY,
            "v1": SESSION_COOKIE_FORMAT_LEGACY,
            "old": SESSION_COOKIE_FORMAT_LEGACY,
            "tagged": SESSION_COOKIE_FORMAT_TAGGED,
            "v2": SESSION_COOKIE_FORMAT_TAGGED,
            "new": SESSION_COOKIE_FORMAT_TAGGED,
            "tagged-v2": SESSION_COOKIE_FORMAT_TAGGED,
        }

        try:
            return aliases[value.strip().lower().replace("_", "-")]
        except KeyError:
            raise ValueError(
                f"Invalid {SESSION_COOKIE_FORMAT_CONFIG}={value!r}; expected "
                "'auto', 'legacy', or 'tagged'."
            ) from None

    def get_write_format(self, app: Flask) -> str:
        """Return the wire format used when writing the next cookie."""
        mode = self.get_cookie_format(app)

        if mode == SESSION_COOKIE_FORMAT_LEGACY:
            return SESSION_COOKIE_FORMAT_LEGACY

        # "auto" migrates to the tagged format; "tagged" stays on it.
        return SESSION_COOKIE_FORMAT_TAGGED

    def read_session_cookie(self, app: Flask, request: Request) -> SessionCookieRead:
        """Phase 1: read and verify the request's session cookie."""
        codec = self.build_session_codec(app)

        if codec is None or not self.is_cookie_enabled(app):
            return SessionCookieRead.degraded(REASON_TRANSPORT_DISABLED)

        raw = request.cookies.get(self.get_cookie_name(app))
        max_age = int(app.permanent_session_lifetime.total_seconds())
        return codec.read(raw, max_age=max_age)

    @staticmethod
    def _log_degraded(read: SessionCookieRead) -> None:
        """Log a degradation using only the stable reason code."""
        if read.status != SESSION_READ_DEGRADED or read.reason is None:
            return

        if read.reason in {
            REASON_UNKNOWN_VERSION,
            REASON_MALFORMED,
            REASON_INVALID_DATA,
            REASON_UNSUPPORTED_PAYLOAD,
        }:
            logger.warning(
                "Session cookie rejected (%s); using an empty session.",
                read.reason,
            )
        else:
            logger.debug(
                "Session cookie not accepted (%s); using an empty session.",
                read.reason,
            )

    @staticmethod
    def _ensure_response_headers(response: Response) -> None:
        """Confirm the response can receive a ``Set-Cookie`` header.

        This is the "header is obtainable" gate of the write phase. It runs
        after serialization and validation and before the cookie is committed.
        """
        headers = getattr(response, "headers", None)

        if headers is None or not callable(getattr(headers, "add", None)):
            raise SessionCookieCommitError(SAFE_SESSION_WRITE_ERROR)

    def open_session(self, app: Flask, request: Request) -> SecureCookieSession | None:
        state = SessionCookieState(transport_enabled=self.is_cookie_enabled(app))

        if not state.transport_enabled:
            # Cookie transport explicitly disabled: provide a normal, ephemeral
            # session for the request without reading the incoming cookie.
            # save_session will not persist it through any channel.
            session = self.session_class()
            session._cookie_state = state  # type: ignore[attr-defined]
            return session

        codec = self.build_session_codec(app)

        if codec is None:
            # No secret key configured. The request context falls back to a
            # NullSession whose mutations raise a helpful error.
            return None

        # Phase 1: read, verify and identify the cookie.
        read = codec.read(
            request.cookies.get(self.get_cookie_name(app)),
            max_age=int(app.permanent_session_lifetime.total_seconds()),
        )
        self._log_degraded(read)

        if read.status == SESSION_READ_LOADED:
            # Phase 2: validate and migrate the decoded data to a plain dict.
            data = codec.migrate(read)
            session = self.session_class(data)
            state.mark_loaded(read.format or SESSION_COOKIE_FORMAT_LEGACY, read.version)
        else:
            # Bad signature, unknown version, expiry or malformed payload:
            # safe explicit degradation to an empty session, never a partial
            # migration or an exception into the view.
            session = self.session_class()
            state.mark_degraded(read.reason or REASON_MALFORMED)

        session._cookie_state = state  # type: ignore[attr-defined]
        return session

    def save_session(
        self, app: Flask, session: SessionMixin, response: Response
    ) -> None:
        name = self.get_cookie_name(app)
        domain = self.get_cookie_domain(app)
        path = self.get_cookie_path(app)
        secure = self.get_cookie_secure(app)
        partitioned = self.get_cookie_partitioned(app)
        samesite = self.get_cookie_samesite(app)
        httponly = self.get_cookie_httponly(app)

        state = getattr(session, "_cookie_state", None)

        # Add a "Vary: Cookie" header if the session was accessed at all.
        if session.accessed:
            response.vary.add("Cookie")

        # Cookie transport disabled (config or empty name): never persist.
        if not self.is_cookie_enabled(app) or not name:
            return

        # If the session is modified to be empty, remove the cookie.
        # If the session is empty, return without setting the cookie.
        if not session:
            if session.modified:
                response.delete_cookie(
                    name,
                    domain=domain,
                    path=path,
                    secure=secure,
                    partitioned=partitioned,
                    samesite=samesite,
                    httponly=httponly,
                )
                response.vary.add("Cookie")

                if isinstance(state, SessionCookieState):
                    state.mark_deleted()

            return

        if not self.should_set_cookie(app, session):
            return

        write_format = self.get_write_format(app)
        expires = self.get_expiration_time(app, session)

        codec = self.build_session_codec(app)

        if codec is None:
            # A non-null session with no signing key is a configuration error;
            # do not write an unsigned or unparseable cookie.
            raise SessionCookieError(
                "The session secret key is not configured; the cookie was not written."
            )

        # Phase 3a (write/serialize): produce the complete new cookie value
        # from a copy of the session. Neither the response nor the session's
        # baseline state is mutated yet.
        try:
            value, version = codec.encode(dict(session), write_format)

            # Phase 3b (validate): round-trip the value and confirm the
            # response exposes writable headers before committing.
            codec.verify(value, write_format)
            self._ensure_response_headers(response)
        except SessionCookieError:
            raise
        except (TypeError, ValueError, KeyError) as e:
            # An unsupported session value cannot be serialized. Fail with a
            # safe message and leave the previous browser cookie untouched.
            raise SessionCookieEncodeError(SAFE_SESSION_WRITE_ERROR) from e

        # Phase 3c (commit): write the header. Only after this succeeds do we
        # replace the recorded baseline, so a commit failure cannot leave the
        # in-memory session claiming a browser value that was never sent.
        response.set_cookie(
            name,
            value,
            expires=expires,
            httponly=httponly,
            domain=domain,
            path=path,
            secure=secure,
            partitioned=partitioned,
            samesite=samesite,
        )
        response.vary.add("Cookie")

        if isinstance(state, SessionCookieState):
            state.mark_committed(write_format, version)
