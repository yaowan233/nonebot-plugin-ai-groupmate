"""Local Sign in with ChatGPT client. Run this file directly, outside NoneBot."""

import os
import json
import time
import uuid
import base64
import hashlib
import secrets
import argparse
import tempfile
import webbrowser
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit, urlencode

import jwt
import httpx
from filelock import FileLock

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
DYNAMIC_CLIENT = "dynamic_agent_client"
CALLBACK = "/auth/callback"


class PlanError(RuntimeError):
    """Safe to display. Never include raw token responses, URLs or headers."""


def plan_home() -> Path:
    return Path(
        os.environ.get("GROUPMATE_CHATGPT_HOME") or Path.home() / ".config" / "ai-groupmate" / "chatgpt"
    ).expanduser()


def _protect(home: Path) -> None:
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if home.is_symlink() or (
        os.name != "nt" and (home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o077)
    ):
        raise PlanError("请使用仅当前用户可访问的独立授权目录（权限 0700）。")


def _save(path: Path, value: dict) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _credentials(home: Path) -> dict:
    path = home / "account.json"
    if not path.is_file():
        raise PlanError("尚未登录 ChatGPT，请先在本机完成授权。")
    return json.loads(path.read_text(encoding="utf-8"))


def _identity(client: httpx.Client, token: str, client_id: str, nonce: str | None) -> str:
    header = jwt.get_unverified_header(token)
    jwks = client.get(ISSUER + "/.well-known/jwks.json").raise_for_status().json()
    key = next((k for k in jwks["keys"] if k.get("kid") == header["kid"] and k["kty"] == "RSA"), None)
    if not key:
        raise PlanError("未找到匹配的 OpenAI 签名密钥。")
    claims = jwt.decode(
        token,
        jwt.PyJWK.from_dict(key, algorithm="RS256").key,
        algorithms=["RS256"],
        audience=client_id,
        issuer=ISSUER,
        options={"require": ["sub", "exp", "iat", "aud", "iss"]},
    )
    if nonce is not None and claims.get("nonce") != nonce:
        raise PlanError("登录校验失败，请重新登录。")
    return claims["sub"]


def _exchange(home: Path, client_id: str, grant: dict, previous: dict, nonce: str | None = None) -> dict:
    with httpx.Client(timeout=20) as client:
        result = client.post(TOKEN_URL, data={"resource": RESOURCE, "client_id": client_id, **grant})
        if result.is_error:
            raise PlanError(f"ChatGPT 授权失败（HTTP {result.status_code}），请检查网络或重新登录。")
        data = result.json()
        if nonce is not None or data.get("id_token"):
            subject = _identity(client, data["id_token"], client_id, nonce)
            if previous and previous["sub"] != subject:
                raise PlanError("登录账号变更，请先退出原账号。")
        else:
            subject = previous["sub"]
    scopes = data["scope"].split() if "scope" in data else (previous.get("scopes", []) if nonce is None else [])
    if PLAN_SCOPE not in scopes:
        raise PlanError("未授予 ChatGPT 套餐使用权限。")
    account = {
        "client_id": client_id,
        "sub": subject,
        "scopes": scopes,
        "access_token": data["access_token"],
        "expires_at": time.time() + int(data["expires_in"]),
        "refresh_token": data.get("refresh_token") or (previous.get("refresh_token") if nonce is None else None),
        "id_token": data.get("id_token") or previous.get("id_token"),
    }
    if not account["access_token"] or not account["refresh_token"]:
        raise PlanError("未取得可续期的授权，请重新登录。")
    _save(home / "account.json", account)
    return account


def access_token(home: Path, rejected: str | None = None) -> str:
    _protect(home)
    with FileLock(home / "account.lock", timeout=25):
        account = _credentials(home)
        if PLAN_SCOPE not in account["scopes"]:
            raise PlanError("未授予 ChatGPT 套餐使用权限。")
        if account["expires_at"] <= time.time() + 90 or account["access_token"] == rejected:
            account = _exchange(
                home,
                account["client_id"],
                {
                    "grant_type": "refresh_token",
                    "refresh_token": account["refresh_token"],
                },
                account,
            )
        return account["access_token"]


def _callback(url: str, state: str, existing: str | None) -> tuple[str, str]:
    query = parse_qs(urlsplit(url).query)
    if urlsplit(url).path != CALLBACK or query.get("state") != [state]:
        raise PlanError("回调地址或登录状态不匹配。")
    if "error" in query or len(query.get("code", [])) != 1:
        raise PlanError("未完成授权。")
    clients = query.get("client_id", [existing])
    if (
        len(clients) != 1
        or not clients[0]
        or clients[0] == DYNAMIC_CLIENT
        or (existing and existing != clients[0])
    ):
        raise PlanError("ChatGPT 客户端注册信息不匹配。")
    return clients[0], query["code"][0]


def login(home: Path, port: int, manual: bool) -> None:
    previous = _credentials(home) if (home / "account.json").exists() else {}
    host_path = home / "host.json"
    if not host_path.exists():
        _save(host_path, {"id": uuid.uuid4().urn})
    host_id = json.loads(host_path.read_text(encoding="utf-8"))["id"]
    # Upgrade bare UUIDs written by the initial client without changing host identity.
    if not host_id.startswith(("urn:", "did:key:")):
        host_id = uuid.UUID(host_id).urn
        _save(host_path, {"id": host_id})
    state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    answer = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self):
            if urlsplit(self.path).path != CALLBACK or parse_qs(urlsplit(self.path).query).get("state") != [state]:
                self.send_error(400)
                return
            answer.append(self.path)
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(b"Return to the Groupmate terminal to check sign-in.")

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        redirect = f"http://127.0.0.1:{server.server_port}{CALLBACK}"
        params = {
            "client_id": previous.get("client_id", DYNAMIC_CLIENT),
            "ext_agent_host_id": host_id,
            "response_type": "code",
            "resource": RESOURCE,
            "redirect_uri": redirect,
            "scope": f"openid profile email offline_access resource.invoke {PLAN_SCOPE}",
            "state": state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
        }
        if not previous:
            params["agent_name_hint"] = "NoneBot AI Groupmate"
        url = ISSUER + "/api/accounts/authorize?" + urlencode(params)
        if manual:
            print("仅在自己的浏览器打开此临时登录链接，请勿转发。\n" + url, flush=True)
        elif not webbrowser.open(url):
            raise PlanError("浏览器未打开。可在自己的终端使用 login --manual。")
        deadline = time.monotonic() + 240
        while not answer:
            server.timeout = deadline - time.monotonic()
            if server.timeout <= 0:
                raise PlanError("登录超时。")
            server.handle_request()
    client_id, code = _callback(answer[0], state, previous.get("client_id"))
    _exchange(
        home,
        client_id,
        {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect, "code_verifier": verifier},
        previous,
        nonce,
    )


def models(home: Path) -> list[str]:
    headers = {"Authorization": "Bearer " + access_token(home)}
    result = httpx.get(RESOURCE + "/models", headers=headers, timeout=20).raise_for_status()
    return [m["slug"] for m in result.json()["models"] if m.get("visibility") == "list"]


def logout(home: Path) -> bool:
    with FileLock(home / "account.lock", timeout=25):
        account = _credentials(home)
        try:
            for delay in (0, 1, 2):
                time.sleep(delay)
                try:
                    result = httpx.post(
                        ISSUER + "/api/accounts/oauth/revoke",
                        timeout=8,
                        data={
                            "client_id": account["client_id"],
                            "token_type_hint": "refresh_token",
                            "token": account["refresh_token"],
                        },
                    )
                    if result.status_code < 500:
                        return result.status_code == 200
                except httpx.RequestError:
                    continue
            return False
        finally:
            (home / "account.json").unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Groupmate 本机 ChatGPT 授权管理")
    sub = parser.add_subparsers(dest="action", required=True)
    auth = sub.add_parser("login")
    auth.add_argument("--port", type=int, default=1455)
    auth.add_argument("--manual", action="store_true")
    sub.add_parser("models")
    sub.add_parser("status")
    sub.add_parser("logout")
    args = parser.parse_args()
    home = plan_home()
    try:
        _protect(home)
        if args.action == "login":
            with FileLock(home / "account.lock", timeout=1):
                login(home, args.port, args.manual)
            print("ChatGPT 授权已保存。使用 models 查看可用模型。")
        elif args.action == "models":
            print("\n".join(models(home)))
        elif args.action == "status":
            print("已保存本机授权" if (home / "account.json").is_file() else "尚未登录")
        elif args.action == "logout":
            print("已退出" if logout(home) else "已清除本地授权，远程撤销未确认，请到 ChatGPT 设置中断开连接。")
        return 0
    except PlanError as error:
        print(error)
    except Exception as error:
        print(f"授权管理失败（{type(error).__name__}）。请检查本机凭据、网络和时间。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
