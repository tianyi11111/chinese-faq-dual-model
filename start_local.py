"""Start the FAQ inference API and Gradio together on Windows or another local host."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError

from local_runtime import LOOPBACK_HOST, configure_local_runtime, local_http_opener


PROJECT_DIR = Path(__file__).resolve().parent
STARTUP_TIMEOUT = 90


def port_number(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("端口需要在 1 到 65535 之间。")
    return port


def check_port(port: int) -> None:
    with socket.socket() as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind((LOOPBACK_HOST, port))
        except OSError:
            raise RuntimeError(f"本机端口 {port} 无法监听，请关闭已有服务或选择其他端口。") from None


def wait_for_service(process: subprocess.Popen, url: str, label: str, *, health: bool = False) -> None:
    opener = local_http_opener()
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"{label}已退出（状态码 {code}），请查看上方日志。")
        try:
            with opener.open(url, timeout=1.5) as response:
                if health and json.load(response).get("status") != "ready":
                    raise RuntimeError("FAQ 后端未就绪，请查看模型和数据加载日志。")
                return
        except HTTPError as error:
            error.close()
            if health or error.code != 503:
                raise RuntimeError(f"{label}返回 HTTP {error.code}，请查看上方日志。") from None
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"{label}启动超时（{STARTUP_TIMEOUT} 秒），请查看上方日志。")


def main() -> int:
    parser = argparse.ArgumentParser(description="在本机启动中文 FAQ 后端与 Gradio。")
    parser.add_argument("--backend-port", type=port_number, default=8000)
    parser.add_argument("--frontend-port", type=port_number)
    parser.add_argument("--legacy", action="store_true", help="启动原有黑色 Gradio 页面")
    args = parser.parse_args()
    frontend_port = args.frontend_port or (7860 if args.legacy else 7861)
    if frontend_port == args.backend_port:
        parser.error("前端和后端端口需要不同。")

    api = f"http://{LOOPBACK_HOST}:{args.backend_port}"
    frontend = f"http://{LOOPBACK_HOST}:{frontend_port}"
    configure_local_runtime()
    environment = {**os.environ, "FAQ_API_BASE_URL": api}
    jobs = []
    try:
        for port in (args.backend_port, frontend_port):
            check_port(port)
        backend = subprocess.Popen(
            [sys.executable, "-u", "start_backend.py", "--port", str(args.backend_port)],
            cwd=PROJECT_DIR, env=environment,
        )
        jobs.append(backend)
        wait_for_service(backend, f"{api}/health", "FAQ 后端", health=True)

        script = "app.py" if args.legacy else "start_frontend.py"
        gradio = subprocess.Popen(
            [sys.executable, "-u", script, "--port", str(frontend_port)],
            cwd=PROJECT_DIR, env=environment,
        )
        jobs.append(gradio)
        wait_for_service(gradio, f"{frontend}/", "Gradio 前端")
        print(f"本地 FAQ 已就绪。浏览器打开 {frontend}/", flush=True)
        print(f"本地接口说明 {api}/docs。按 Ctrl+C 停止前端和后端。", flush=True)
        while all(process.poll() is None for process in jobs):
            time.sleep(0.5)
        raise RuntimeError("前后端中的一个服务已经退出，请查看上方日志。")
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as error:
        print(f"启动或运行失败。{error}", file=sys.stderr)
        return 1
    finally:
        for process in reversed(jobs):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
