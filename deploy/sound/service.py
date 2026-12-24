"""Private, single-purpose Codex Sound worker. Standard library, Linux only."""

import os
import re
import json
import time
import wave
import asyncio
import tempfile
from array import array
from pathlib import Path
from contextlib import asynccontextmanager
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

HOME = Path.home()
CACHE = HOME / "clips"
SOCKET = Path("/ipc/service.sock")
MAX_BYTES = 10 * 1024 * 1024
MAX_DAILY = int(os.getenv("SOUND_DAILY_SECONDS", "300"))
PREFIX = {
    "effect": "Original sound effect, no music.",
    "ambience": "Original ambient soundscape, no music.",
    "instrumental": "Original instrumental music.",
}


def validate(brief):
    if (not isinstance(brief, dict) or set(brief) != {"kind", "description", "seconds"}
            or brief["kind"] not in PREFIX or type(brief["seconds"]) is not int or not 1 <= brief["seconds"] <= 30
            or not isinstance(brief["description"], str)
            or not re.fullmatch(r"[^\x00-\x1f]{2,800}", brief["description"])):
        raise ValueError("bad brief")


@asynccontextmanager
async def session():
    """An empty, ephemeral thread, no model turn. No prompts reach the Codex agent."""
    with tempfile.TemporaryDirectory() as work:
        proc = await asyncio.create_subprocess_exec(
            os.getenv("CODEX_BIN", "/opt/sound/codex"), "app-server", "--listen", "stdio://",
            cwd=work, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=8 * 1024 * 1024,
        )
        pipe, output = proc.stdin, proc.stdout
        if pipe is None or output is None:
            raise RuntimeError("No Codex pipes")
        counter = 0

        async def rpc(method, params):
            nonlocal counter
            counter += 1
            message = {"method": method, "params": params, "jsonrpc": "2.0"}
            if method != "initialized":
                message["id"] = counter
            pipe.write(json.dumps(message).encode() + b"\n")
            await pipe.drain()
            if method == "initialized":
                return {}
            while True:
                reply = json.loads(await output.readline())
                if "method" in reply and "id" in reply:
                    raise PermissionError("interactive confirmation required")
                if reply.get("id") == counter:
                    if "error" in reply:
                        raise RuntimeError("Codex RPC rejected")
                    return reply["result"]

        try:
            async def initialize():
                await rpc("initialize", {"clientInfo": {"name": "groupmate_sound", "title": "Groupmate Sound", "version": "1"}})
                await rpc("initialized", {})
                start = await rpc("thread/start", {"cwd": work, "ephemeral": True, "approvalPolicy": "on-request", "sandbox": "read-only"})
                tid = start["thread"]["id"]
                catalog = await rpc("mcpServerStatus/list", {"threadId": tid, "serverName": "codex_apps", "detail": "toolsAndAuthOnly"})
                tools = next((s["tools"] for s in catalog["data"] if s["name"] == "codex_apps"), {})
                allowed = ("sound.generate_audio", "sound.get_audio_result")
                if not all(tools.get(k, {}).get("_meta", {}).get("connector_id") == "connector_openai_audiogen" for k in allowed):
                    raise PermissionError("Sound not available")

                return tid, allowed

            tid, allowed = await asyncio.wait_for(initialize(), 60)

            async def call(name, arguments):
                if name not in allowed:
                    raise PermissionError
                return await rpc("mcpServer/tool/call", {"threadId": tid, "server": "codex_apps", "tool": name, "arguments": arguments})

            yield call
        finally:
            pipe.close()
            try:
                await asyncio.wait_for(proc.wait(), 4)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download(link, path):
    """Trust only Sound's signed resources. No redirects, filenames or URLs supplied by callers."""
    size = link.get("size")
    url = link["_meta"]["openai/downloadUrl"]
    parsed = urlsplit(url)
    if (link.get("type") != "resource_link" or not link["uri"].startswith("sediment://")
            or parsed.scheme != "https" or not re.fullmatch(r"sdmnt[a-z0-9]+\.oaiusercontent\.com", parsed.netloc)
            or type(size) is not int or not 0 < size <= MAX_BYTES):
        raise ValueError("invalid Sound resource")
    with build_opener(NoRedirects()).open(url, timeout=45) as response:
        data = response.read(size + 1)
        if response.status != 200 or len(data) != size:
            raise ValueError
    if path.suffix == ".wav" and (data[:4] != b"RIFF" or data[8:12] != b"WAVE"):
        raise ValueError
    temp = path.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(path)


def playable(path):
    """Reject blank receipts and truncated clips before any chat can offer them."""
    if not path.is_file():
        return False
    with wave.open(str(path), "rb") as stream:
        channels = stream.getnchannels()
        frames = stream.getnframes()
        if (channels not in (1, 2) or stream.getsampwidth() != 2
                or not 8000 <= stream.getframerate() <= 96000
                or not 0 < frames <= stream.getframerate() * 31):
            return False
        raw = stream.readframes(frames)
        return len(raw) == frames * channels * 2 and any(abs(sample) > 16 for sample in array("h", raw))


def receipt(result):
    text = "\n".join(item["text"] for item in result.get("content", []) if item.get("type") == "text")
    meta = result.get("structuredContent") or {}
    code = str(meta.get("status", "")).lower()
    links = {item["mimeType"]: item for item in result.get("content", []) if item.get("type") == "resource_link"}
    match = re.search(r"task[_ ]id[\s:=`]+([\w-]+)", text, re.I)
    task = meta.get("task_id") or (match[1] if match else None)
    wait = re.search(r"(?:in|after|wait)\s+(\d+)\s*s", text, re.I)
    delay = max(3, int(meta.get("retry_after_seconds") or (wait[1] if wait else 10)))
    if code == "blocked" or re.search(r"\bblocked\b", text, re.I):
        state = "blocked"
    elif result.get("isError") or code in {"failed", "error", "unconfirmed"}:
        state = "failed"
    elif links:
        state = "ready"
    elif code in {"pending", "unknown"}:
        state = code
    elif re.search(r"\b(pending|in progress|still generating)\b", text, re.I):
        state = "pending"
    else:
        state = "unknown"
    return state, task, delay, links


async def generate(brief, base):
    validate(brief)
    caption = (PREFIX[brief["kind"]] + " " + brief["description"]
               + " No speech, vocals, artist imitation, or reproduction of existing recordings or compositions.")
    async with session() as call:
        result = await call("sound.generate_audio", {"caption": {"description": caption}, "seconds": brief["seconds"]})
        checked = recovered = False
        task = None
        while True:
            state, current, delay, links = receipt(result)
            task = task or current
            if state == "ready":
                for mime, ext in (("audio/wav", ".wav"), ("application/octet-stream", ".dat")):
                    path = base.with_suffix(ext)
                    if mime in links and not path.exists():
                        await asyncio.to_thread(download, links[mime], path)
                if recovered or not task or all(base.with_suffix(s).exists() for s in (".wav", ".dat")):
                    return "ready" if await asyncio.to_thread(playable, base.with_suffix(".wav")) else "failed"
                recovered = True
            elif state == "pending" and task:
                await asyncio.sleep(delay)
            elif state == "unknown" and task and not checked:
                checked = True
            else:
                return state
            result = await call("sound.get_audio_result", {"task_id": task})


def save(path, job):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(job))
    temp.replace(path)


def cleanup():
    spent = 0
    for path in CACHE.glob("*.json"):
        job = json.loads(path.read_bytes())
        age = time.time() - job["time"]
        if age < 86400:
            spent += job["seconds"]
        if age > 90 * 86400:
            for ext in (".wav", ".dat", ".partial", ".json"):
                path.with_suffix(ext).unlink(missing_ok=True)
    return spent


async def run_job(path, job, brief):
    try:
        job["status"] = await asyncio.wait_for(generate(brief, path), 960)
    except Exception as error:
        print("Sound request interrupted", type(error).__name__, flush=True)
        job["status"] = "unknown"
    save(path, job)
    print("Sound", job["status"], flush=True)


async def handle(reader, writer):
    try:
        request = json.loads(await asyncio.wait_for(reader.readline(), 3))
        key = request["key"]
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError
        path = CACHE / (key + ".json")
        brief = request.get("brief")
        status = "missing"
        if path.exists():
            status = json.loads(path.read_bytes())["status"]
        elif brief is not None:
            validate(brief)
            if queue.full() or cleanup() + brief["seconds"] > MAX_DAILY:
                status = "limit"
            else:
                status = "pending"
                job = {"time": time.time(), "seconds": brief["seconds"], "status": status}
                save(path, job)
                queue.put_nowait((path, job, brief))
        data = path.with_suffix(".wav").read_bytes() if status == "ready" else b""
        writer.write(json.dumps({"status": status, "size": len(data)}).encode() + b"\n" + data)
        await asyncio.wait_for(writer.drain(), 6)
    except (ValueError, KeyError, TypeError, OSError, asyncio.TimeoutError):
        pass
    finally:
        writer.close()


queue: asyncio.Queue = asyncio.Queue(maxsize=4)


async def main():
    os.umask(0o077)
    CACHE.mkdir(mode=0o700, exist_ok=True)
    cleanup()
    for path in CACHE.glob("*.json"):
        job = json.loads(path.read_bytes())
        if job["status"] == "pending":
            save(path, {**job, "status": "unknown"})
    if SOCKET.is_socket():
        SOCKET.unlink()
    while True:
        try:
            async with session():
                print("Sound connector verified", flush=True)
            break
        except Exception as error:
            print("Waiting for Sound access", type(error).__name__, flush=True)
            await asyncio.sleep(60)
    server = await asyncio.start_unix_server(handle, path=SOCKET, limit=4096)
    try:
        async with server:
            while True:
                await run_job(*await queue.get())
    finally:
        SOCKET.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(main())
