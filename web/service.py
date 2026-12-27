"""Start and stop this checkout's single Linux evaluation service."""

import argparse
from contextlib import suppress
import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from web.common import ROOT, RUNS, RUNTIME, read

PID_FILE = RUNTIME / "web.pid"
LOG = RUNTIME / "logs/web"
COMMAND = [str(RUNTIME / "web/bin/python"), "-m", "uvicorn", "web.server:app"]


def server_args(pid):
    """Never signal a process on the strength of a stale PID or port number."""
    proc = Path("/proc") / str(pid)
    with suppress(OSError, UnicodeError):
        args = proc.joinpath("cmdline").read_bytes().decode().split("\0")
        if args[:4] == COMMAND and proc.joinpath("cwd").samefile(ROOT):
            return args
    return None


def current():
    if PID_FILE.exists():
        value = PID_FILE.read_text().strip()
        if value.isdecimal() and server_args(int(value)):
            return int(value)
    # Recover an older launch or a missing PID file using the exact command and checkout.
    for proc in Path("/proc").glob("[0-9]*"):
        if server_args(proc.name):
            return int(proc.name)
    return None


def announce(pid):
    args = server_args(pid)
    if not args:
        raise SystemExit("测评服务已退出，请检查日志")
    host = args[args.index("--host") + 1] if "--host" in args else "127.0.0.1"
    port = args[args.index("--port") + 1] if "--port" in args else "8000"
    if host == "0.0.0.0":
        host = "127.0.0.1"
    print(f"测评服务已启动，PID {pid}，地址 http://{host}:{port}/")
    print("停止服务请运行 bash web/stop.sh")


def start(background):
    pid = current()
    if pid:
        announce(pid)
        return
    host = os.environ.get("HOST") or "0.0.0.0"
    port = os.environ.get("PORT") or "7860"
    if not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise SystemExit("PORT 应在 1 到 65535 之间")
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".server.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("此项目已有实例持锁，请检查其他工作空间的测评服务") from None
        if (RUNS / ".worker.json").exists():
            raise SystemExit("上次服务异常退出，请先运行 bash web/stop.sh 检查残留测评进程")
    try:
        with socket.create_server((host, int(port))):
            pass
    except OSError as exc:
        raise SystemExit(f"无法监听 {host}:{port}，请检查地址或换用其他 PORT。{exc}") from None
    command = [*COMMAND, "--host", host, "--port", port, "--no-access-log"]
    if not background:
        PID_FILE.write_text(f"{os.getpid()}\n")
        os.execv(command[0], command)
    with LOG.open("ab") as log:
        proc = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    PID_FILE.write_text(f"{proc.pid}\n")
    for _ in range(200):
        if proc.poll() is not None:
            PID_FILE.unlink(missing_ok=True)
            raise SystemExit(f"启动失败，请查看 {LOG}")
        try:
            with socket.create_connection((host if host != "0.0.0.0" else "127.0.0.1", int(port)), timeout=0.2):
                announce(proc.pid)
                return
        except OSError:
            time.sleep(0.1)
    raise SystemExit(f"服务仍在启动，PID {proc.pid}，请查看 {LOG}")


def stop_orphan():
    """Recover a job left in its own session by an abruptly killed web process."""
    marker = RUNS / ".worker.json"
    worker = read(marker)
    if not worker:
        return
    group = worker["pid"]
    tag = os.fsencode(f"EVAL_WEB_DIR={RUNS / worker['job']}")

    def belongs_to_job():
        for proc in Path("/proc").glob("[0-9]*"):
            with suppress(OSError):
                if os.getsid(int(proc.name)) == group and tag in (proc / "environ").read_bytes().split(b"\0"):
                    return True
        return False

    if belongs_to_job():
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not belongs_to_job():
                break
            with suppress(ProcessLookupError):
                os.killpg(group, sig)
                # /proc/*/environ can disappear while a CUDA process is still exiting.
                for _ in range(30):
                    os.killpg(group, 0)
                    time.sleep(0.1)
        if belongs_to_job():
            raise SystemExit(f"测评进程组 {group} 仍未退出")
        print(f"已清理残留测评进程组 {group}")
    marker.unlink(missing_ok=True)


def stop():
    pid = current()
    if pid:
        for sig, timeout in [(signal.SIGTERM, 12), (signal.SIGKILL, 3)]:
            if not server_args(pid):
                break
            with suppress(ProcessLookupError):
                os.kill(pid, sig)
            deadline = time.monotonic() + timeout
            while server_args(pid) and time.monotonic() < deadline:
                time.sleep(0.1)
        if server_args(pid):
            raise SystemExit(f"进程 {pid} 仍未退出，请检查 {LOG}")
        print(f"测评服务已停止，PID {pid}")
    else:
        print("当前没有运行中的测评服务")
    PID_FILE.unlink(missing_ok=True)
    stop_orphan()


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("start").add_argument("--background", action="store_true")
    actions.add_parser("stop")
    args = parser.parse_args()
    # Serialize management operations. The descriptor closes on exec.
    with (RUNTIME / "web.control.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if args.action == "start":
            start(args.background)
        else:
            stop()


if __name__ == "__main__":
    main()
