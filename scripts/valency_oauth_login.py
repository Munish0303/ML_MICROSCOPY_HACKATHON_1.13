r"""One-click OAuth 2.1 PKCE login helper for Valency MCP (https://labs.valency.io/mcp).

Opens the Valency OAuth sign-in page in your default browser, captures the localhost
callback, and caches the access/refresh tokens in D:\Microscopy_Hackathon\.valency_tokens.json
so SpectroTrack-MCP can execute live Valency MCP queries automatically.
"""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional

import httpx2 as httpx
from mcp import ClientSession
from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider, TokenStorage
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken


ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = ROOT / ".valency_tokens.json"
MCP_URL = "https://labs.valency.io/mcp"
CALLBACK_PORT = 18765
REDIRECT_URI = f"http://127.0.0.1:{CALLBACK_PORT}/callback"


class FileTokenStorage(TokenStorage):
    """Persists MCP OAuth tokens and dynamic client registration to a local JSON file."""

    def __init__(self, path: Path):
        self.path = path
        self._data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    async def get_tokens(self) -> Optional[OAuthToken]:
        raw = self._data.get("tokens")
        return OAuthToken.model_validate(raw) if raw else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._data["tokens"] = tokens.model_dump(mode="json")
        self._save()

    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        raw = self._data.get("client_info")
        return OAuthClientInformationFull.model_validate(raw) if raw else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._data["client_info"] = client_info.model_dump(mode="json")
        self._save()


async def login_and_verify() -> None:
    code_future: asyncio.Future = asyncio.get_running_loop().create_future()
    loop = asyncio.get_running_loop()

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            code = qs.get("code", [None])[0]
            state = qs.get("state", [None])[0]
            iss = qs.get("iss", [None])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<h2>Valency MCP authenticated! You may close this tab.</h2>")
            if code and not code_future.done():
                loop.call_soon_threadsafe(code_future.set_result, AuthorizationCodeResult(code=code, state=state, iss=iss))

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", CALLBACK_PORT), CallbackHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def redirect_handler(auth_url: str) -> None:
        print(f"\n[Valency OAuth] Opening browser for sign-in:\n  {auth_url}\n", flush=True)
        webbrowser.open(auth_url)

    async def callback_handler():
        return await code_future

    storage = FileTokenStorage(TOKEN_FILE)
    oauth = OAuthClientProvider(
        server_url=MCP_URL,
        client_metadata=OAuthClientMetadata(
            client_name="SpectroTrack-MCP",
            redirect_uris=[REDIRECT_URI],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            scope="email profile offline_access",
        ),
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )

    try:
        async with httpx.AsyncClient(auth=oauth, timeout=30.0) as http_client:
            async with streamable_http_client(MCP_URL, http_client=http_client) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    print(f"[Valency OAuth] Connected! Cached tokens in {TOKEN_FILE}", flush=True)
                    print("[Valency OAuth] Available MCP tools:", [t.name for t in tools.tools], flush=True)
    finally:
        server.shutdown()


if __name__ == "__main__":
    asyncio.run(login_and_verify())
