"""The executor service.

`docs/threat-model.md` has said, since Phase 2, that `python_exec` is a resource limiter and
not a security boundary: it runs as the same UID as the agent, and anything executing there
can read `/proc/self/environ` and therefore the LLM API key. The document's answer was "the
real boundary is the container in Phase 6." This is that container.

The architecture is one seam, not one flag:

    ┌──────────────┐   HTTP    ┌──────────────────┐
    │  api service │ ────────► │ executor service │
    │  holds keys  │           │  holds NOTHING   │
    │  has egress  │           │  no egress       │
    └──────────────┘           └──────────────────┘

The executor has no LLM credentials, no warehouse credentials, no network egress, and a
distinct service account with no IAM bindings. Arbitrary code execution inside it buys the
attacker a container with nothing in it.

That is a deployment property, and deployment properties rot silently. So it is also asserted
in code: :func:`assert_no_secrets` runs at import and the process **refuses to start** if a
credential is visible in its environment. A misconfigured Cloud Run revision that mounts the
API's secrets into the executor does not quietly become insecure -- it crash-loops, which is
what you want a misconfiguration to do. The same goes for the key that verifies the API's
signature: a deployed executor without one would accept code from anyone who can reach it, so
it does not start either.
"""

from __future__ import annotations

import os
import re
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from campaign_copilot.service.request_auth import RequestVerifier
from campaign_copilot.tools.python_exec import PythonSandbox, SandboxConfig, session_scope

__all__ = [
    "ExecRequest",
    "ExecResponse",
    "SecretsVisibleError",
    "UnsignedRequestsError",
    "assert_no_secrets",
    "create_app",
]

#: Anything matching these is a credential, and the executor may not see one.
_SECRET_PATTERN = re.compile(r"(API_KEY|SECRET|TOKEN|PASSWORD|CREDENTIALS|_PRIVATE_KEY)$", re.I)

#: Cloud Run injects these. They are not credentials.
_ALLOWED = frozenset(
    {
        "PATH",
        "HOME",
        "HOSTNAME",
        "PORT",
        "K_SERVICE",
        "K_REVISION",
        "K_CONFIGURATION",
        "PYTHONPATH",
        "LANG",
        "LC_ALL",
        "TZ",
    }
)


class SecretsVisibleError(RuntimeError):
    """The executor can see a credential. It must not run."""


class UnsignedRequestsError(RuntimeError):
    """The executor is deployed and could not tell the API's requests from anyone else's."""


def assert_no_secrets(environ: dict[str, str] | None = None) -> None:
    """Refuse to start if any credential is visible.

    The executor's whole value is that arbitrary code execution inside it is uninteresting.
    A single mounted secret destroys that, silently, and nothing else in the system would
    notice. So it is checked, loudly, at startup.
    """
    env = os.environ if environ is None else environ
    visible = sorted(k for k in env if _SECRET_PATTERN.search(k) and k not in _ALLOWED)
    if visible:
        raise SecretsVisibleError(
            "The executor can see credentials in its environment: "
            f"{visible}. It runs untrusted code and must hold nothing. "
            "Remove these bindings from the executor's service account and revision."
        )


class ExecRequest(BaseModel):
    """One cell of agent-authored Python."""

    code: str
    session_id: str = Field(default="default", max_length=64)


class ExecResponse(BaseModel):
    """The sandbox's verdict, serialized."""

    ok: bool
    content: str
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None


def create_app(
    sandbox: PythonSandbox | None = None, environ: dict[str, str] | None = None
) -> FastAPI:
    """Build the executor app.

    `environ` is injectable because `assert_no_secrets()` reads the real process environment,
    and every developer with `ANTHROPIC_API_KEY` exported could not run the test suite
    (docs/AUDIT.md, R2-5). A safety check that makes the tests fail is a safety check somebody
    weakens. The production path still reads `os.environ`.
    """
    assert_no_secrets(environ)
    engine = sandbox or PythonSandbox(config=SandboxConfig())
    app = FastAPI(title="campaign-copilot executor", docs_url=None, redoc_url=None)
    environment = os.environ if environ is None else environ
    public_key = environment.get("CC_EXECUTOR_SIGNING_PUBLIC_KEY")
    # Cloud Run always sets K_SERVICE, so this check cannot be forgotten in a deployment. The
    # compose file and the tests run without a key, on a network only the API can reach.
    deployed = "K_SERVICE" in environment or environment.get("CC_ENVIRONMENT") == "production"
    if deployed and not public_key:
        raise UnsignedRequestsError(
            "CC_EXECUTOR_SIGNING_PUBLIC_KEY is not set, so this executor would run code from "
            "any caller. Set it to the public half of the API's signing key."
        )
    verifier = RequestVerifier.from_base64(public_key) if public_key else None

    @app.middleware("http")
    async def authenticate_execution(request: Request, call_next: Any) -> Any:
        if request.url.path not in {"/exec", "/reset"} or verifier is None:
            return await call_next(request)
        body = await request.body()
        valid = verifier.verify(
            timestamp=request.headers.get("X-CC-Timestamp", ""),
            nonce=request.headers.get("X-CC-Nonce", ""),
            signature=request.headers.get("X-CC-Signature", ""),
            method=request.method,
            path=request.url.path,
            body=body,
        )
        if not valid:
            return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await call_next(request)

    @app.get("/health")
    @app.get("/healthz", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/exec", response_model=ExecResponse)
    def execute(request: ExecRequest) -> ExecResponse:
        # The sandbox reads the session from this variable and nowhere else, so that the model
        # cannot choose one (docs/AUDIT.md, P1-4). The API sets it on its side of the wire.
        # This side did not, and every conversation shared one namespace (R11-5).
        token = session_scope.set(request.session_id)
        try:
            result = engine.run(code=request.code)
        finally:
            session_scope.reset(token)
        return ExecResponse(
            ok=result.ok,
            content=result.content,
            data=result.data,
            error_code=result.error_code,
        )

    @app.post("/reset")
    def reset(request: ExecRequest) -> dict[str, str]:
        engine.reset(request.session_id)
        return {"status": "reset"}

    return app
