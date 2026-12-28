"""Launch gateway, ML/DL workers and Streamlit as independent processes."""
import argparse, os, socket, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def available(port):
    with socket.socket() as s:
        try: s.bind(("127.0.0.1",port)); return True
        except OSError: return False

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--subset",default="FD001",choices=["FD001","FD002","FD003","FD004"])
    p.add_argument("--ml-dir")
    p.add_argument("--dl-dir")
    p.add_argument("--api-port",type=int,default=8010)
    p.add_argument("--ml-port",type=int,default=8011)
    p.add_argument("--dl-port",type=int,default=8012)
    p.add_argument("--ui-port",type=int,default=8510)
    p.add_argument("--no-ui",action="store_true")
    a=p.parse_args()
    os.chdir(ROOT)
    root=Path("artifacts") if a.subset=="FD001" else Path("artifacts")/a.subset
    dirs={"ml":Path(a.ml_dir) if a.ml_dir else root/"ml","dl":Path(a.dl_dir) if a.dl_dir else root/"dl"}
    import json
    for group,d in dirs.items():
        if (d/"manifest.json").is_file():
            meta=json.loads((d/"manifest.json").read_text())
            if meta["config"]["subset"]!=a.subset: p.error(f"{d} is not {a.subset}")
    active=[g for g,d in dirs.items() if (d/"manifest.json").is_file()]
    if not active: p.error("No trained artifacts. See V2 guide.")
    ports={"ml":a.ml_port,"dl":a.dl_port}
    all_ports=[a.api_port]+[ports[g] for g in active]+([] if a.no_ui else [a.ui_port])
    if len(set(all_ports))!=len(all_ports) or any(not available(x) for x in all_ports):
        p.error("Port occupied or duplicated. Choose other --api-port, --ml-port, --dl-port, --ui-port.")
    env=dict(os.environ,PYTHONPATH=str(ROOT),PM_ML_DIR=str(dirs["ml"]),PM_DL_DIR=str(dirs["dl"]),
             PM_ML_URL=f"http://127.0.0.1:{a.ml_port}",PM_DL_URL=f"http://127.0.0.1:{a.dl_port}",
             PREDICTMAINT_API=f"http://127.0.0.1:{a.api_port}")
    children=[]
    def start(module,args,extra=None):
        child=subprocess.Popen([sys.executable,"-m",module,*args],env={**env,**(extra or {})},cwd=ROOT)
        children.append(child)
        return child
    def ready(port,child):
        for _ in range(120):
            if child.poll() is not None: raise RuntimeError(f"Process on {port} exited ({child.returncode})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
                    if r.status==200: return
            except OSError: pass
            time.sleep(.5)
        raise RuntimeError(f"Server on {port} did not become ready")
    try:
        for group in active:
            child=start("uvicorn",["api.main:app","--host","127.0.0.1","--port",str(ports[group])],
                        {"PREDICTMAINT_ARTIFACTS":str(dirs[group])})
            ready(ports[group],child)
        gateway=start("uvicorn",["api.gateway:app","--host","127.0.0.1","--port",str(a.api_port)])
        ready(a.api_port,gateway)
        if not a.no_ui:
            start("streamlit",["run","dashboard/v2.py","--server.address","127.0.0.1","--server.port",str(a.ui_port)])
        print(f"PredictMaint V2: http://127.0.0.1:{a.ui_port} | API: http://127.0.0.1:{a.api_port}/docs",flush=True)
        while all(c.poll() is None for c in children): time.sleep(1)
        raise RuntimeError("A V2 process stopped. Check logs.")
    except KeyboardInterrupt: pass
    finally:
        for c in children:
            if c.poll() is None: c.terminate()
        for c in children:
            try: c.wait(timeout=5)
            except subprocess.TimeoutExpired: c.kill(); c.wait()

if __name__=="__main__": main()
