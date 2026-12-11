"""Capture real ThreatLens pages with an installed Chrome/Edge browser.

Run from the repository root with the development dependencies installed:

    python scripts/capture_screenshots.py

The script starts local API and Streamlit processes, requests a live Flow
Inspector explanation, writes 1440x1000 screenshots to docs/screenshots, and
stops the processes when finished. Set THREATLENS_BROWSER_PATH to override
browser discovery.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import requests
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_DIR = ROOT / "docs" / "screenshots"
HOST = "127.0.0.1"


def _find_browser() -> str:
    configured = os.getenv("THREATLENS_BROWSER_PATH")
    candidates = [configured] if configured else []
    candidates.extend(
        [
            shutil.which("msedge"),
            shutil.which("chrome"),
            shutil.which("chromium"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "/usr/bin/google-chrome",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
        ]
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError(
        "Chrome or Edge was not found. Install a browser or set THREATLENS_BROWSER_PATH."
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_url(
    url: str,
    process: subprocess.Popen,
    expected_model_version: str | None = None,
    timeout: float = 60,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Process exited before becoming ready: {process.args}")
        try:
            response = requests.get(url, timeout=1)
            if response.ok:
                if expected_model_version is None:
                    return
                payload = response.json()
                if (
                    payload.get("model_loaded") is True
                    and payload.get("model_version") == expected_model_version
                ):
                    return
        except (requests.RequestException, ValueError):
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Service did not become ready with the expected model: {url}")


def _cdp_call(websocket, sequence: list[int], method: str, params: dict[str, Any] | None = None):
    sequence[0] += 1
    call_id = sequence[0]
    websocket.send(json.dumps({"id": call_id, "method": method, "params": params or {}}))
    while True:
        message = json.loads(websocket.recv(timeout=20))
        if message.get("id") != call_id:
            continue
        if "error" in message:
            raise RuntimeError(f"Browser command {method} failed: {message['error']}")
        return message.get("result", {})


def _evaluate(websocket, sequence: list[int], expression: str) -> Any:
    result = _cdp_call(
        websocket,
        sequence,
        "Runtime.evaluate",
        {"expression": expression, "returnByValue": True, "awaitPromise": True},
    )
    if result.get("exceptionDetails"):
        raise RuntimeError(f"Browser evaluation failed: {result['exceptionDetails']}")
    return result.get("result", {}).get("value")


def _wait_for_text(
    websocket,
    sequence: list[int],
    expected: str,
    timeout: float = 45,
) -> str:
    deadline = time.monotonic() + timeout
    last_text = ""
    while time.monotonic() < deadline:
        last_text = str(
            _evaluate(websocket, sequence, "document.body ? document.body.innerText : ''") or ""
        )
        if expected.casefold() in last_text.casefold():
            return last_text
        time.sleep(0.25)
    raise TimeoutError(f"Page did not render {expected!r}; observed: {last_text[:300]!r}")


def _capture(websocket, sequence: list[int], path: Path) -> None:
    result = _cdp_call(
        websocket,
        sequence,
        "Page.captureScreenshot",
        {"format": "png", "captureBeyondViewport": False, "fromSurface": True},
    )
    path.write_bytes(base64.b64decode(result["data"]))


def capture() -> list[Path]:
    browser = _find_browser()
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    api_port = _free_port()
    dashboard_port = _free_port()
    while dashboard_port == api_port:
        dashboard_port = _free_port()
    api_url = f"http://{HOST}:{api_port}"
    dashboard_url = f"http://{HOST}:{dashboard_port}"
    expected_model_version = json.loads(
        (ROOT / "artifacts" / "model_metadata.json").read_text(encoding="utf-8")
    )["model_version"]
    env = os.environ.copy()
    env["THREATLENS_API_URL"] = api_url
    processes: list[subprocess.Popen] = []
    profile = tempfile.TemporaryDirectory(prefix="threatlens-browser-")

    try:
        api = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.api.main:app",
                "--host",
                HOST,
                "--port",
                str(api_port),
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(api)
        _wait_for_url(f"{api_url}/health", api, expected_model_version=expected_model_version)
        dashboard = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "src/dashboard/app.py",
                "--server.address",
                HOST,
                "--server.port",
                str(dashboard_port),
                "--server.headless",
                "true",
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(dashboard)
        _wait_for_url(f"{dashboard_url}/_stcore/health", dashboard)

        debug_port = _free_port()
        chrome = subprocess.Popen(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--hide-scrollbars",
                "--no-first-run",
                "--remote-allow-origins=*",
                f"--remote-debugging-port={debug_port}",
                f"--user-data-dir={profile.name}",
                "--window-size=1440,1000",
                f"{dashboard_url}/",
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(chrome)

        target_url = f"http://{HOST}:{debug_port}/json/list"
        deadline = time.monotonic() + 30
        target = None
        while time.monotonic() < deadline:
            if chrome.poll() is not None:
                raise RuntimeError("Headless browser exited before opening the dashboard.")
            try:
                targets = requests.get(target_url, timeout=1).json()
                target = next(
                    (
                        item
                        for item in targets
                        if item.get("type") == "page"
                        and item.get("url", "").startswith(dashboard_url)
                    ),
                    None,
                )
                if target:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.25)
        if target is None:
            raise TimeoutError("Could not connect to the headless browser page.")

        screenshots: list[Path] = []
        with connect(
            target["webSocketDebuggerUrl"],
            origin=f"http://{HOST}:{debug_port}",
            open_timeout=10,
        ) as websocket:
            sequence = [0]
            _cdp_call(websocket, sequence, "Page.enable")
            _cdp_call(websocket, sequence, "Runtime.enable")
            _cdp_call(
                websocket,
                sequence,
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False},
            )

            pages = [
                ("overview", "/", "THREATLENS · Research prototype"),
                ("alerts", "/Alerts", "THREATLENS · Research prototype"),
                ("flow-inspector", "/Flow_Inspector", "Flow feature values"),
                ("model-card", "/Model_Card", "THREATLENS · Research prototype"),
            ]
            for name, route, expected in pages:
                _cdp_call(websocket, sequence, "Page.navigate", {"url": f"{dashboard_url}{route}"})
                _wait_for_text(websocket, sequence, expected)
                if name == "overview":
                    labels = _evaluate(
                        websocket,
                        sequence,
                        "Array.from(document.querySelectorAll('a')).map(link => link.innerText.trim()).filter(Boolean)",
                    )
                    missing = {"Overview", "Alerts", "Flow Inspector", "Model Card"} - set(
                        labels or []
                    )
                    if missing:
                        raise RuntimeError(
                            f"Dashboard navigation is missing page labels: {sorted(missing)}"
                        )
                if name == "flow-inspector":
                    click = _evaluate(
                        websocket,
                        sequence,
                        "(() => { const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('Request live explanation')); if (!b) return false; b.click(); return true; })()",
                    )
                    if not click:
                        raise RuntimeError("Flow Inspector explanation button was not found.")
                    _wait_for_text(
                        websocket, sequence, "Top five impacts on attack log-odds", timeout=60
                    )
                    _wait_for_text(
                        websocket, sequence, "THREATLENS · Research prototype", timeout=60
                    )
                output = SCREENSHOT_DIR / f"{name}.png"
                _capture(websocket, sequence, output)
                screenshots.append(output)
        return screenshots
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        for process in reversed(processes):
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        profile.cleanup()


def main() -> int:
    screenshots = capture()
    for screenshot in screenshots:
        print(f"Captured {screenshot.relative_to(ROOT)} ({screenshot.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
