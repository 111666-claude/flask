"""Structured, content-negotiated error diagnostics.

This module provides the small, framework-level building blocks for turning
a failure into a safe, correlatable error response:

1. :class:`ErrorDiagnostic` is the *single pinned description* of an error
   occurrence: its category, the public (client-safe) message, and a unique
   diagnostic id. It is created once per failure episode and never mutated.
2. :class:`BusinessError` is the exception applications raise for expected
   business/domain failures. It carries the same public information plus an
   optional safe ``details`` mapping.
3. :func:`negotiate_error_representation` chooses ``"json"`` or ``"html"``
   from the request's ``Accept`` header using quality values and header
   order as the tie-breaker.
4. :meth:`ErrorDiagnostic.to_payload` / :meth:`ErrorDiagnostic.to_html`
   render the pinned description using only safe, escaped data. The raw
   internal exception text is never part of the diagnostic.

The Flask application wires these pieces into the dispatch pipeline. User
error handlers always take precedence; the diagnostic rendering is only the
built-in default (and the last-resort fallback when an error handler itself
fails).

.. versionadded:: 3.2
"""

from __future__ import annotations

import dataclasses
import re
import typing as t
import uuid
from http import HTTPStatus

from markupsafe import escape
from werkzeug.exceptions import HTTPException

if t.TYPE_CHECKING:  # pragma: no cover
    from .wrappers import Request

#: Response header used to correlate a client-visible error with server logs.
DIAGNOSTIC_ID_HEADER = "X-Diagnostic-Id"

#: Prefix applied to every generated diagnostic id so it is obvious in logs.
DIAGNOSTIC_ID_PREFIX = "flask-"

#: Diagnostic ids supplied by the caller (for example an idempotency key) are
#: restricted to a safe character set and length so they can never inject
#: headers or markup.
_DIAGNOSTIC_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

#: Media types that are rendered as JSON. The ``+json`` suffix is handled
#: separately by :func:`_media_family`.
_JSON_MEDIA_TYPES = frozenset(
    {"application/json", "application/problem+json", "application/vnd.api+json"}
)

#: Media types that are rendered as HTML.
_HTML_MEDIA_TYPES = frozenset({"text/html", "application/xhtml+xml"})

Representation = t.Literal["json", "html"]


def new_diagnostic_id() -> str:
    """Return a fresh, globally unique diagnostic id.

    The id is random (UUID4 hex) and prefixed with :data:`DIAGNOSTIC_ID_PREFIX`
    so log lines and support tickets can be searched for it directly.
    """
    return f"{DIAGNOSTIC_ID_PREFIX}{uuid.uuid4().hex}"


def normalize_diagnostic_id(value: str | None) -> str | None:
    """Validate a caller-supplied diagnostic/correlation id.

    Returns the value when it is a non-empty string of at most 64 characters
    from ``[A-Za-z0-9._-]``. Anything else (including ``None``) returns
    ``None`` so the caller generates a fresh id instead.
    """
    if isinstance(value, str) and _DIAGNOSTIC_ID_RE.fullmatch(value):
        return value
    return None


def status_reason(status_code: int) -> str:
    """Return the standard HTTP reason phrase for *status_code*.

    Falls back to ``"Error"`` for codes without a registered phrase.
    """
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "Error"


def _media_family(media_type: str) -> Representation | None:
    """Classify a lower-cased media type as ``json``, ``html`` or ``None``."""
    if media_type in _JSON_MEDIA_TYPES or media_type.endswith("+json"):
        return "json"
    if media_type in _HTML_MEDIA_TYPES:
        return "html"
    return None


def negotiate_error_representation(accept_header: str | None) -> Representation:
    """Choose the error representation for an ``Accept`` header value.

    Quality values (``;q=...``) decide the preferred family. When the two
    families have equal quality, the one listed first in the header wins.
    ``*/*`` accepts both families; on a complete tie (for example a bare
    ``*/*`` or no ``Accept`` header) JSON is chosen as the API-oriented
    default.

    >>> negotiate_error_representation("application/json")
    'json'
    >>> negotiate_error_representation("text/html")
    'html'
    >>> negotiate_error_representation(
    ...     "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8"
    ... )
    'html'
    >>> negotiate_error_representation("application/json;q=0.9, text/html;q=0.8")
    'json'
    """
    if not accept_header or not accept_header.strip():
        return "json"

    # family -> (quality, order of the token that supplied the quality)
    scores: dict[Representation, tuple[float, int]] = {}

    for order, token in enumerate(accept_header.split(",")):
        parts = token.split(";")
        media_type = parts[0].strip().lower()
        quality = 1.0

        for param in parts[1:]:
            param = param.strip()
            if param.lower().startswith("q="):
                try:
                    quality = float(param[2:])
                except ValueError:
                    quality = 0.0

        if quality <= 0.0:
            continue

        families: tuple[Representation, ...]
        if media_type == "*/*":
            families = ("json", "html")
        else:
            family = _media_family(media_type)
            families = (family,) if family is not None else ()

        for family in families:
            current = scores.get(family)
            if current is None or quality > current[0]:
                scores[family] = (quality, order)

    json_score = scores.get("json")
    html_score = scores.get("html")

    if json_score is None and html_score is None:
        return "json"
    if html_score is None:
        return "json"
    if json_score is None:
        return "html"

    if json_score[0] != html_score[0]:
        return "json" if json_score[0] > html_score[0] else "html"

    # Equal quality: earlier token in the header wins. A wildcard supplies the
    # same order to both families; the deterministic tie-break is JSON.
    if json_score[1] != html_score[1]:
        return "json" if json_score[1] < html_score[1] else "html"
    return "json"


def select_error_representation(request: Request) -> Representation:
    """Convenience wrapper around :func:`negotiate_error_representation`."""
    return negotiate_error_representation(request.headers.get("Accept"))


@dataclasses.dataclass(frozen=True, slots=True)
class ErrorDiagnostic:
    """An immutable, fully pinned description of one error occurrence.

    Instances are created by :func:`classify_error` (or directly by callers)
    and then rendered into a response. The same instance is reused across the
    handling chain of one request so the diagnostic id stays stable.

    :param category: Machine-readable error category slug, for example
        ``"business_error"`` or ``"internal_error"``.
    :param message: The client-safe public message. It must never contain
        raw internal exception text.
    :param diagnostic_id: The correlation id recorded in logs and returned
        to the client in the body and ``X-Diagnostic-Id`` header.
    :param status_code: The HTTP status code for the response.
    :param details: Optional client-safe structured details.
    """

    category: str
    message: str
    diagnostic_id: str
    status_code: int = 500
    details: dict[str, t.Any] = dataclasses.field(default_factory=dict)

    def to_payload(self) -> dict[str, t.Any]:
        """Return the JSON-serializable public error envelope."""
        return {
            "category": self.category,
            "message": self.message,
            "diagnostic_id": self.diagnostic_id,
            "status_code": self.status_code,
            "details": dict(self.details),
        }

    def to_plain_text(self) -> str:
        """Return a minimal safe plain-text representation."""
        return (
            f"{status_reason(self.status_code)} ({self.status_code})\n"
            f"{self.message}\n"
            f"Diagnostic ID: {self.diagnostic_id}\n"
        )

    def to_html(self) -> str:
        """Return a complete, self-contained, escaped HTML error page.

        No template engine or external resource is involved, so rendering
        the diagnostic page cannot fail because of missing templates or
        configuration.
        """
        reason = escape(status_reason(self.status_code))
        category = escape(self.category)
        message = escape(self.message)
        diagnostic_id = escape(self.diagnostic_id)

        details_html = ""
        if self.details:
            rows = "".join(
                f"<tr><th>{escape(str(key))}</th><td>{escape(str(value))}</td></tr>"
                for key, value in self.details.items()
            )
            details_html = (
                '<section class="details"><h2>Details</h2><table>'
                f"<tbody>{rows}</tbody></table></section>"
            )

        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{reason} &middot; {category}</title>
<style>
:root {{ color-scheme: light dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0;
       font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
       background: #f6f7f9; color: #1f2933; }}
main {{ max-width: 42rem; margin: 4rem auto; padding: 0 1.25rem; }}
.card {{ background: #fff; border: 1px solid #e2e6ea; border-radius: 12px;
         padding: 2rem; box-shadow: 0 1px 3px rgba(15, 23, 42, .08); }}
h1 {{ margin: 0 0 .5rem; font-size: 1.6rem; }}
.category {{ display: inline-block; font-size: .75rem; letter-spacing: .08em;
              text-transform: uppercase; color: #52606d; background: #eef1f4;
              border-radius: 999px; padding: .25rem .75rem; margin-bottom: 1rem; }}
.message {{ font-size: 1.05rem; line-height: 1.6; margin: 0 0 1.25rem; }}
.diagnostic {{ margin: 0; padding: .85rem 1rem; background: #f0f4f8;
               border-radius: 8px; font-size: .9rem; }}
.diagnostic code {{ font-family: ui-monospace, SFMono-Regular, Menlo,
                    Consolas, monospace;
                    word-break: break-all; }}
.hint {{ margin: 1rem 0 0; font-size: .85rem; color: #52606d; }}
.details {{ margin-top: 1.25rem; }}
.details h2 {{ font-size: .95rem; margin: 0 0 .5rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
th, td {{ text-align: left; padding: .4rem .6rem; border-bottom: 1px solid #e2e6ea;
           vertical-align: top; }}
th {{ width: 35%; color: #52606d; font-weight: 600; }}
@media (prefers-color-scheme: dark) {{
  body {{ background: #0f172a; color: #e2e8f0; }}
  .card {{ background: #1e293b; border-color: #334155; }}
  .category {{ background: #334155; color: #cbd5e1; }}
  .diagnostic {{ background: #0b1220; }}
  .hint, .details h2, th {{ color: #94a3b8; }}
  th, td {{ border-bottom-color: #334155; }}
}}
</style>
</head>
<body>
<main>
  <div class="card">
    <span class="category">{category}</span>
    <h1>{reason} <span class="status">({self.status_code})</span></h1>
    <p class="message">{message}</p>
    <p class="diagnostic">Diagnostic ID:
      <code id="diagnostic-id"
            data-diagnostic-id="{diagnostic_id}">{diagnostic_id}</code>
    </p>
    {details_html}
    <p class="hint">If you contact support, please provide the diagnostic ID so
      the server logs can be correlated with this response.</p>
  </div>
</main>
</body>
</html>
"""


class BusinessError(Exception):
    """A safe, client-facing business or domain error.

    Raise this from a view (or from code called by a view) to signal an
    expected failure such as a validation problem, a conflict, or a missing
    resource that is not one of the built-in HTTP errors.

    When no registered error handler claims the exception, Flask renders a
    content-negotiated :class:`ErrorDiagnostic` response: JSON for an
    ``Accept: application/json`` client and a safe HTML page for browsers.
    The response and the server log share a unique ``diagnostic_id``.

    Unlike a raw ``Exception``, the ``message`` and ``details`` are considered
    public and are never replaced by internal exception text. Any underlying
    internal failure should be chained with ``raise BusinessError(...) from
    cause``; the cause is logged server-side with its traceback but is never
    sent to the client.

    Applications that register their own handler for ``BusinessError`` (or
    for a base class such as ``Exception``) keep full control; the built-in
    diagnostic rendering is only the default.

    :param message: The public, human-readable error message.
    :param category: Machine-readable category slug. Defaults to
        ``"business_error"``.
    :param status_code: HTTP status code for the response. Defaults to
        ``400 Bad Request``.
    :param diagnostic_id: Optional caller-supplied correlation/idempotency id.
        It is validated against a safe character set; invalid values cause a
        fresh id to be generated.
    :param details: Optional mapping of safe, structured public details.

    .. versionadded:: 3.2
    """

    def __init__(
        self,
        message: str = "Business error",
        *,
        category: str = "business_error",
        status_code: int = 400,
        diagnostic_id: str | None = None,
        details: dict[str, t.Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message: str = message
        """The public message sent to the client."""

        self.category: str = category
        """The machine-readable error category."""

        self.status_code: int = status_code
        """The HTTP status code used for the diagnostic response."""

        self.details: dict[str, t.Any] = dict(details or {})
        """Safe structured details included in the public response."""

        self.diagnostic_id: str | None = normalize_diagnostic_id(diagnostic_id)
        """A caller-supplied correlation id, if it passed validation."""

    def to_diagnostic(self, diagnostic_id: str | None = None) -> ErrorDiagnostic:
        """Pin this business error into an immutable :class:`ErrorDiagnostic`.

        The explicit *diagnostic_id* argument wins, then a validated id
        supplied at construction, then a freshly generated id.
        """
        return ErrorDiagnostic(
            category=self.category,
            message=self.message,
            diagnostic_id=diagnostic_id or self.diagnostic_id or new_diagnostic_id(),
            status_code=self.status_code,
            details=self.details,
        )


def classify_error(
    exc: BaseException, *, diagnostic_id: str | None = None
) -> ErrorDiagnostic:
    """Classify *exc* into a pinned, public-safe :class:`ErrorDiagnostic`.

    This is the single classification step used before a representation is
    selected. It never includes raw messages from unexpected exceptions in
    the public message:

    * :class:`BusinessError` contributes its own category/message/details;
    * :class:`~werkzeug.exceptions.HTTPException` 4xx errors use their
      (static, intended-public) description; 5xx errors and everything else
      collapse to the generic ``internal_error`` / ``Internal Server Error``
      description so internal details cannot leak;
    * a supplied *diagnostic_id* is used when valid, otherwise a new id is
      generated.
    """
    supplied = normalize_diagnostic_id(diagnostic_id)

    if isinstance(exc, BusinessError):
        return exc.to_diagnostic(supplied)

    if isinstance(exc, HTTPException):
        code = exc.code if isinstance(exc.code, int) else 500
        diagnostic_id = supplied or new_diagnostic_id()

        if code >= 500:
            return ErrorDiagnostic(
                category="internal_error",
                message="The server encountered an unexpected error.",
                diagnostic_id=diagnostic_id,
                status_code=code,
            )

        description = exc.description
        message = (
            description
            if isinstance(description, str) and description
            else (status_reason(code))
        )
        return ErrorDiagnostic(
            category=f"http_{code}",
            message=message,
            diagnostic_id=diagnostic_id,
            status_code=code,
        )

    return ErrorDiagnostic(
        category="internal_error",
        message="The server encountered an unexpected error.",
        diagnostic_id=supplied or new_diagnostic_id(),
        status_code=500,
    )


def pin_diagnostic(exc: BaseException) -> ErrorDiagnostic:
    """Return the pinned diagnostic for *exc*, caching it on the exception.

    The first classification wins and is stored as
    ``exc._flask_error_diagnostic`` so the same failure object is described
    identically if it flows through more than one handling step.
    """
    cached = getattr(exc, "_flask_error_diagnostic", None)
    if isinstance(cached, ErrorDiagnostic):
        return cached

    diagnostic = classify_error(exc)
    try:
        exc._flask_error_diagnostic = diagnostic  # type: ignore[attr-defined]
    except Exception:
        # Some exception objects use slots or otherwise reject attributes;
        # classification still succeeds for this call.
        pass
    return diagnostic


def stamp_diagnostic_id(exc: BaseException, diagnostic_id: str) -> None:
    """Best-effort exposure of the pinned id on *exc* for handler access."""
    try:
        exc._flask_diagnostic_id = diagnostic_id  # type: ignore[attr-defined]
    except Exception:
        pass
