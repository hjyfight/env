"""Launch two independent local validation processes and stop both on Ctrl+C."""
from pathlib import Path
import signal
import socket
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]

def main():
    children=[];stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    # Check both default ports before starting either environment.
    for port in (8891,8892):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:
                probe.bind(('127.0.0.1',port))
            except OSError as exc:
                raise SystemExit(f'端口 {port} 无法使用：{exc}。如环境已运行，请直接打开对应页面。')
    try:
        plugin=ROOT/'gazebo/build/libgo2_twin.so'
        if not plugin.exists() or any(p.stat().st_mtime>plugin.stat().st_mtime for p in (ROOT/'gazebo/TwinSystem.cc',ROOT/'gazebo/CMakeLists.txt')):
            subprocess.run(['bash',str(ROOT/'scripts/build_gazebo.sh')],cwd=ROOT,check=True)
        for name in ('fusion','modeling'):
            children.append(subprocess.Popen(['bash',str(ROOT/'environments'/name/'run.sh')],cwd=ROOT))
        print('环境一 http://127.0.0.1:8891  |  环境二 http://127.0.0.1:8892\nCtrl+C 停止本次启动的两个环境。',flush=True)
        while not stop:
            if any(p.poll() is not None for p in children):
                raise RuntimeError('一个验证环境已退出，请查看其错误输出')
            time.sleep(.2)
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill();p.wait()

if __name__=='__main__':
    main()
