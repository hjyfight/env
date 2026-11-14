"""Stop only the background real-panel process recorded by this project."""
import os
from pathlib import Path
import signal
import time

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'outputs/real/runtime.pid'
if not path.exists():raise SystemExit('没有记录的后台实机面板进程。')
pid=int(path.read_text())
proc=Path('/proc')/str(pid)
try:
    command=(proc/'cmdline').read_bytes().replace(b'\0',b' ')
    cwd=(proc/'cwd').resolve()
except FileNotFoundError:raise SystemExit('记录的后台进程已结束。')
if b'go2sim.app' not in command or b'--real-dual' not in command or cwd!=ROOT:
    raise SystemExit('进程身份与本项目实机面板不匹配，未发送停止信号。')
os.kill(pid,signal.SIGINT)
print(f'已请求后台实机面板 {pid} 正常停止并保存录制。')
deadline=time.monotonic()+10
while proc.exists() and time.monotonic()<deadline:
    try:
        if (proc/'stat').read_text().split()[2]=='Z':break
    except FileNotFoundError:break
    time.sleep(.1)
