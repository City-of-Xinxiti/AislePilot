"""Gateway visitor and service-to-service request context."""

import hashlib
import hmac
import time
from contextvars import ContextVar
from uuid import uuid4

import httpx
from fastapi import HTTPException, Request

principal = ContextVar("principal", default=None)
correlation = ContextVar("correlation", default="")


def signature(secret, method, path, query, visitor, stamp, trace, body):
    data = "\n".join(
        [method, path, query, visitor, stamp, trace, "", hashlib.sha256(body).hexdigest()]
    )
    return hmac.digest(secret.encode(), data.encode(), "sha256").hex()


async def authenticate(request: Request):
    secret = request.app.state.settings.gateway_secret
    if not secret:
        correlation.set(request.state.request_id)
        return
    h = request.headers
    user = h.get("x-aisle-user", "")
    ts = h.get("x-aisle-time", "")
    trace = h.get("x-gateway-request-id", "")
    if (
        not user
        or not trace
        or not ts.isascii()
        or not ts.isdigit()
        or len(ts) > 12
        or abs(time.time() - int(ts)) > 30
    ):
        raise HTTPException(401, "请重新访问。")
    mac = signature(
        secret,
        request.method,
        request.scope["raw_path"].decode("ascii"),
        request.scope["query_string"].decode("ascii"),
        user,
        ts,
        trace,
        await request.body(),
    )
    if not hmac.compare_digest(mac.encode(), h.get("x-aisle-signature", "").encode()):
        raise HTTPException(401, "请重新访问。")
    principal.set(user)
    correlation.set(trace)
    request.state.request_id = trace


class ServiceAuth(httpx.Auth):
    requires_request_body = True

    def __init__(self, secret):
        self.secret = secret

    def auth_flow(self, request):
        user = principal.get() or "pilot-" + uuid4().hex
        ts = str(int(time.time()))
        trace = correlation.get() or uuid4().hex
        path = request.url.raw_path.split(b"?")[0].decode("ascii")
        mac = signature(
            self.secret,
            request.method,
            path,
            request.url.query.decode("ascii"),
            user,
            ts,
            trace,
            request.content,
        )
        request.headers.update(
            {
                "X-Aisle-User": user,
                "X-Aisle-Service": "pilot",
                "X-Aisle-Time": ts,
                "X-Aisle-Signature": mac,
                "X-Gateway-Request-ID": trace,
            }
        )
        yield request
