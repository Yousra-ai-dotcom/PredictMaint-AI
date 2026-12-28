"""Launch fixed local services in independent native model processes."""
import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
# The project is the trusted source of our own imports.
sys.path.insert(0, str(ROOT))
from predictmaint.safe_paths import project_path


def port_number(value):
    try:
        port = int(value)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Port must be an integer.") from exc
    if not 1024 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1024 and 65535.")
    return port


def available(port):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def healthy(port):
    """Only direct loopback HTTP; no proxy, URL input or redirects."""
    port = port_number(port)
    conn = http.client.HTTPConnection("127.0.0.1", port=port, timeout=2)
    try:
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            return response.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def ready(port, child):
    for _ in range(120):
        if child.poll() is not None:
            raise RuntimeError(f"Process on {port} exited ({child.returncode})")
        if healthy(port):
            return
        time.sleep(.5)
    raise RuntimeError(f"Server on {port} did not become ready")


def start_worker(port, directory, env):
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1"],
        env={**env, "UVICORN_PORT": str(port_number(port)),
             "PREDICTMAINT_ARTIFACTS": str(directory)},
        cwd=ROOT, shell=False,
    )


def start_gateway(port, env):
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.gateway:app", "--host", "127.0.0.1"],
        env={**env, "UVICORN_PORT": str(port_number(port))},
        cwd=ROOT, shell=False,
    )


def start_dashboard(port, env):
    return subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "dashboard/v2.py",
         "--server.address", "127.0.0.1"],
        env={**env, "STREAMLIT_SERVER_PORT": str(port_number(port))},
        cwd=ROOT, shell=False,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--ml-dir", help="Model bundle under artifacts/")
    p.add_argument("--dl-dir", help="Model bundle under artifacts/")
    p.add_argument("--api-port", type=port_number, default=8010)
    p.add_argument("--ml-port", type=port_number, default=8011)
    p.add_argument("--dl-port", type=port_number, default=8012)
    p.add_argument("--ui-port", type=port_number, default=8510)
    p.add_argument("--no-ui", action="store_true")
    a = p.parse_args()
    base = Path("artifacts") if a.subset == "FD001" else Path("artifacts") / a.subset
    try:
        dirs = {
            "ml": project_path(a.ml_dir or base / "ml", "artifacts"),
            "dl": project_path(a.dl_dir or base / "dl", "artifacts"),
        }
        active = []
        for group, directory in dirs.items():
            manifest = project_path(directory / "manifest.json", "artifacts")
            if manifest.is_file():
                meta = json.loads(manifest.read_text(encoding="utf-8"))
                if meta["config"]["subset"] != a.subset:
                    p.error(f"{directory} is not {a.subset}")
                active.append(group)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    if not active:
        p.error("No trained artifacts. See V2 guide.")
    ports = {"ml": a.ml_port, "dl": a.dl_port}
    all_ports = [a.api_port] + [ports[g] for g in active] + ([] if a.no_ui else [a.ui_port])
    if len(set(all_ports)) != len(all_ports) or any(not available(x) for x in all_ports):
        p.error("Port occupied or duplicated. Choose other --api-port, --ml-port, --dl-port, --ui-port.")
    # These services communicate locally; inherited proxy variables must not
    # redirect API or dashboard traffic to a remote server.
    local_env = {key: value for key, value in os.environ.items()
                 if key.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}}
    env = dict(local_env, NO_PROXY="127.0.0.1,localhost", PYTHONPATH=str(ROOT), PM_ML_DIR=str(dirs["ml"]),
               PM_DL_DIR=str(dirs["dl"]), PM_ML_URL=f"http://127.0.0.1:{a.ml_port}",
               PM_DL_URL=f"http://127.0.0.1:{a.dl_port}",
               PREDICTMAINT_API=f"http://127.0.0.1:{a.api_port}")
    children = []
    try:
        for group in active:
            child = start_worker(ports[group], dirs[group], env)
            children.append(child)
            ready(ports[group], child)
        gateway = start_gateway(a.api_port, env)
        children.append(gateway)
        ready(a.api_port, gateway)
        if not a.no_ui:
            children.append(start_dashboard(a.ui_port, env))
        print(f"PredictMaint V2: http://127.0.0.1:{a.ui_port} | API: http://127.0.0.1:{a.api_port}/docs", flush=True)
        while all(c.poll() is None for c in children):
            time.sleep(1)
        raise RuntimeError("A V2 process stopped. Check logs.")
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
