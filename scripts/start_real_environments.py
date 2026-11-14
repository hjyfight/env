"""Two processing panels sharing one read-only DDS intake."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    for port in (8991,8992):
        with socket.socket() as sock:
            # Match ThreadingHTTPServer: recently closed listeners may be TIME_WAIT.
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:sock.bind(('127.0.0.1',port))
            except OSError:raise SystemExit(f'端口 {port} 已被占用，请先查看已有实机页面。')
    print('两套实机页面共用一次只读传感器接收，各自维护地图、跟踪和录制。\nCtrl+C 关闭本次启动的页面。',flush=True)
    os.chdir(ROOT)
    if '--background' in sys.argv[1:]:
        directory=ROOT/'outputs/real';directory.mkdir(parents=True,exist_ok=True)
        with (directory/'runtime.log').open('a') as log:
            child=subprocess.Popen(['bash','run_real.sh','--real-dual'],cwd=ROOT,stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        time.sleep(1)
        if child.poll() is not None:raise SystemExit('后台启动失败，请查看 outputs/real/runtime.log')
        (directory/'runtime.pid').write_text(str(child.pid))
        print(f'后台进程 {child.pid}；日志 outputs/real/runtime.log；停止：bash stop_real_environments.sh',flush=True)
        return
    os.execvp('bash',['bash','run_real.sh','--real-dual'])

if __name__=='__main__':main()
