"""Local-only addresses and environment shared by the FAQ entry points."""

import os
from ipaddress import ip_address
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener


LOOPBACK_HOST = "127.0.0.1"
LOCAL_BROWSER_POLICY = (
    b"default-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; "
    b"script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; style-src 'self' 'unsafe-inline'; "
    b"font-src 'self' data:; img-src 'self' data: blob:; media-src 'self' blob:; worker-src 'self' blob:"
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_http_opener():
    return build_opener(ProxyHandler({}), NoRedirect())


class LocalBrowserAssets:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_policy(message):
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                headers.append((b"content-security-policy", LOCAL_BROWSER_POLICY))
            await send(message)

        await self.app(scope, receive, send_with_policy)


def gradio_app_options() -> dict:
    from starlette.middleware import Middleware

    return {"middleware": [Middleware(LocalBrowserAssets)]}


def local_http_origin(value: str, *, numeric_localhost: bool = False) -> str:
    """Validate and normalize a bare HTTP origin on a loopback address."""
    error = "地址必须是本机 HTTP 地址，例如 http://127.0.0.1:8000。"
    try:
        url = urlsplit(value.strip())
        host, port = url.hostname, url.port
        if (url.scheme != "http" or not host or url.username is not None or url.password is not None
                or url.path not in ("", "/") or url.query or url.fragment or port == 0):
            raise ValueError(error)
        if host == "localhost":
            host = LOOPBACK_HOST if numeric_localhost else host
        else:
            address = ip_address(host)
            if not address.is_loopback or "%" in host:
                raise ValueError(error)
            host = f"[{address}]" if address.version == 6 else str(address)
        return f"http://{host}" + (f":{port}" if port is not None else "")
    except ValueError:
        raise ValueError(error) from None


def configure_local_runtime() -> None:
    """Disable optional hosted integrations in the current process."""
    os.environ.update({
        "GRADIO_ANALYTICS_ENABLED": "False",
        "GRADIO_SERVER_NAME": LOOPBACK_HOST,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_DATASETS_OFFLINE": "1",
    })
    bypass = os.environ.get("NO_PROXY", os.environ.get("no_proxy", ""))
    exclude = ",".join(dict.fromkeys(
        part for part in (*bypass.split(","), LOOPBACK_HOST, "localhost", "::1") if part
    ))
    os.environ.update({"NO_PROXY": exclude, "no_proxy": exclude})
