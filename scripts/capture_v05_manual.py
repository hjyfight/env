"""Capture the current V0.5 UI from two new, live simulator processes.

Uses Firefox's native WebDriver protocol without a Selenium dependency.
Existing services are read only; only processes created here receive controls.
"""
from pathlib import Path
import base64
import hashlib
import json
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

import cv2
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/交付文件/V0.5重新截图'
PORTS = {'fusion': 19051, 'modeling': 19052}
DRIVER_PORT = 19445
TIME_DISPLAY = re.compile(
    r'仿真时间|实时倍率|\bTime:|\b\d+(?:\.\d+)?\s*(?:ms|s|Hz|秒|毫秒|分钟)(?![A-Za-z])'
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def http(url, method='GET', payload=None, timeout=8):
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url, data=body, method=method, headers={'Content-Type': 'application/json'}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


def wait_for(call, predicate, timeout=45):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            last = call()
            if predicate(last):
                return last
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(.15)
    raise RuntimeError(f'Timed out: {str(last)[:500]}')


def main():
    global DRIVER_PORT

    def unused_port(preferred):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(('127.0.0.1', preferred))
            except OSError:
                probe.bind(('127.0.0.1', 0))
            return probe.getsockname()[1]

    for name, port in PORTS.items():
        PORTS[name] = unused_port(port)
    DRIVER_PORT = unused_port(DRIVER_PORT)
    (ROOT / '.work').mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='v05_manual_', dir=ROOT / '.work'))
    stage = work / 'screens'
    stage.mkdir()
    source_files = sorted(
        [*ROOT.glob('go2sim/*.py'), *ROOT.glob('web/*'),
         *ROOT.glob('environments/*/environment.json'),
         *ROOT.glob('configs/scenes/*.json'), ROOT / 'configs/sensors.yaml']
    )
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_files}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    provenance = {
        'version': 'V0.5', 'base_commit': commit, 'source_directory': str(ROOT),
        'source_sha256': hashes, 'capture_method': 'Live MuJoCo simulation / Firefox native screenshots',
        'work_directory': str(work), 'existing_services': [], 'instances': {}, 'captures': [],
    }
    # Identify pre-existing pages without controlling or restarting them.
    for port in [8891, 8892]:
        try:
            page = http(f'http://127.0.0.1:{port}/').decode()
            state = json.loads(http(f'http://127.0.0.1:{port}/api/state'))
            record = {
                'port': port, 'title': re.search(r'<title>(.*?)</title>', page).group(1),
                'html_sha256': hashlib.sha256(page.encode()).hexdigest(),
                'has_v05_title': 'Go2 仿真环境 V0.5' in page,
                'has_event_seconds': 'e.time.toFixed' in page,
                'scene': state.get('scene'), 'module': state.get('module'),
                'status': state.get('status'),
            }
            provenance['existing_services'].append(record)
        except (urllib.error.URLError, ConnectionError):
            provenance['existing_services'].append({'port': port, 'available': False})
    processes = []
    logs = []
    session = None
    driver = None
    recordings = {}

    def state(name):
        result = json.loads(http(f'http://127.0.0.1:{PORTS[name]}/api/state'))
        if result.get('status') == 'error':
            raise RuntimeError(result.get('message'))
        return result

    def command(name, action):
        http(f'http://127.0.0.1:{PORTS[name]}/api/control', 'POST', {'action': action})

    def wd(method, path, payload=None):
        return json.loads(http(f'http://127.0.0.1:{DRIVER_PORT}' + path,
                              method, payload, timeout=55))['value']

    def js(script):
        return wd('POST', f'/session/{session}/execute/sync', {'script': script, 'args': []})

    def unchanged():
        if any(sha(ROOT / name) != digest for name, digest in hashes.items()):
            raise RuntimeError('Source changed during capture')

    def capture(name, filename, selector=None):
        unchanged()
        wait_for(lambda: js('return Array.from(document.images).filter(e=>'
                            'e.getBoundingClientRect().height>0).every(e=>e.complete&&e.naturalWidth>0)'),
                 bool, timeout=20)
        text = js('return document.body.innerText')
        if TIME_DISPLAY.search(text):
            raise RuntimeError('Time display remains on page: ' + text)
        snapshot = state(name)
        if selector:
            element = wd('POST', f'/session/{session}/element',
                         {'using': 'css selector', 'value': selector})
            identity = element['element-6066-11e4-a52e-4f735466cecf']
            data = wd('GET', f'/session/{session}/element/{identity}/screenshot')
        else:
            data = wd('GET', f'/session/{session}/moz/screenshot/full')
        target = stage / filename
        target.write_bytes(base64.b64decode(data))
        (stage / (target.stem + '.txt')).write_text(
            '\n'.join(line.rstrip() for line in text.splitlines()) + '\n'
        )
        provenance['captures'].append({
            'file': filename, 'environment': name, 'scene': snapshot['scene'],
            'url': f'http://127.0.0.1:{PORTS[name]}/', 'selector': selector,
            'seq': snapshot['seq'], 'observed_map_cells': snapshot['map']['observed_cells'],
            'scene_events': (snapshot.get('changes') or {}).get('total_events'),
            'size': list(Image.open(target).size), 'sha256': sha(target),
            'time_display_check': 'passed',
        })
        print('captured ' + filename, flush=True)

    try:
        # Start each profile directly from the verified source tree on unused ports.
        for name, port in PORTS.items():
            log = (work / (name + '.log')).open('w')
            logs.append(log)
            process = subprocess.Popen(
                ['bash', 'run_demo.sh', '--environment', name, '--port', str(port)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
            processes.append(process)
            provenance['instances'][name] = {'port': port, 'pid': process.pid}
        for name, process in zip(PORTS, processes):
            current = wait_for(lambda: state(name), lambda s: s.get('seq', 0) >= 5)
            actual = http(f'http://127.0.0.1:{PORTS[name]}/').decode()
            expected = (ROOT / 'web/index.html').read_text().replace(
                'window.GO2_ENV = null;',
                'window.GO2_ENV = ' + json.dumps(current['environment'], ensure_ascii=False).replace('<', '\\u003c') + ';'
            ).replace('window.GO2_SCENES = {};',
                      'window.GO2_SCENES = ' + json.dumps(
                          {'perimeter': '周界巡逻', 'building_rooms': '多房间探测'},
                          ensure_ascii=False).replace('<', '\\u003c') + ';')
            if actual != expected:
                raise RuntimeError('Served HTML differs from current source: ' + name)
            assert current['environment']['id'] == name
            assert current['actor_count'] == 2
            assert current['scene'] == ('perimeter' if name == 'fusion' else 'building_rooms')
            assert 'e.time.toFixed' not in actual
            assert Path(f'/proc/{process.pid}/cwd').resolve() == ROOT
            provenance['instances'][name].update(
                scene=current['scene'], module=current['module'], served_html_matches_source=True,
                served_html_sha256=hashlib.sha256(actual.encode()).hexdigest(),
                command_line=Path(f'/proc/{process.pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(),
                cwd=str(Path(f'/proc/{process.pid}/cwd').resolve()),
            )
            command(name, 'pause')
            wait_for(lambda: state(name), lambda s: s['status'] == 'paused')
        print('Both live instances match V0.5 source', flush=True)
        log = (work / 'geckodriver.log').open('w')
        logs.append(log)
        driver = subprocess.Popen(
            ['/snap/bin/geckodriver', '--host', '127.0.0.1', '--port', str(DRIVER_PORT)],
            stdout=log, stderr=subprocess.STDOUT,
        )
        wait_for(lambda: wd('GET', '/status'), lambda s: s.get('ready'))
        result = wd('POST', '/session', {'capabilities': {'alwaysMatch': {
            'browserName': 'firefox', 'moz:firefoxOptions': {'args': ['-headless']},
        }}})
        session = result['sessionId']
        provenance['browser'] = result['capabilities']
        wd('POST', f'/session/{session}/window/rect', {'width': 1440, 'height': 1100})
        for name in PORTS:
            wd('POST', f'/session/{session}/url', {'url': f'http://127.0.0.1:{PORTS[name]}/'})
            wait_for(lambda: js('return document.getElementById("engine").textContent'),
                     lambda s: s == '已暂停')
            visible = js('return {map:!document.getElementById("mapCard").hidden,'
                         'changes:!document.getElementById("changesCard").hidden,'
                         'title:document.getElementById("title").textContent}')
            assert visible['map'] == (name == 'modeling')
            assert visible['changes'] == (name == 'modeling')
            provenance['instances'][name]['visible_panels'] = visible
            if name == 'modeling':
                capture(name, 'modeling_map_initial.png', '#mapCard')
            command(name, 'record')
            command(name, 'resume')
            first = wait_for(lambda: state(name), lambda s: s.get('recording') and s['status'] == 'running')
            recordings[name] = first['output']
            # Enough live observations for a readable route, map, and target table.
            wait_for(lambda: state(name),
                     lambda s: s.get('seq', 0) >= first['seq'] + 20 and len(s.get('tracks', [])) >= 1)
            wait_for(lambda: js('return document.getElementById("engine").textContent'),
                     lambda s: s == '仿真运行中')
            if name == 'fusion':
                capture(name, 'fusion_full.png')
                capture(name, 'fusion_detect.png', '#fusion')
                capture(name, 'fusion_tracks.png', '#tracks')
                capture(name, 'fusion_cloud.png', '.cloud')
                capture(name, 'fusion_depth.png', '#depth')
                capture(name, 'fusion_metrics.png', '.metrics')
                capture(name, 'fusion_recording.png', '.toolbar')
                # Pause this process and prove the other process can advance.
                command(name, 'pause')
                frozen = wait_for(lambda: state(name), lambda s: s['status'] == 'paused')
                before = state('modeling')['seq']
                command('modeling', 'resume')
                wait_for(lambda: state('modeling'), lambda s: s['seq'] > before + 1)
                assert state(name)['seq'] == frozen['seq']
                command('modeling', 'pause')
                wait_for(lambda: state('modeling'), lambda s: s['status'] == 'paused')
                provenance['independent_pause_check'] = 'passed'
                capture(name, 'fusion_paused.png', '.metrics')
                command(name, 'resume')
                wait_for(lambda: state(name), lambda s: s['status'] == 'running')
            else:
                capture(name, 'modeling_full.png')
                capture(name, 'modeling_map.png', '#mapCard')
                capture(name, 'modeling_camera.png', '#fusion')
                capture(name, 'modeling_tracks.png', '#tracks')
                capture(name, 'modeling_changes.png', '#changesCard')
                # A crop of the native screenshot makes the event labels readable in Word.
                panel = Image.open(stage / 'modeling_changes.png')
                rectangle = [0, 0, min(600, panel.width), panel.height]
                panel.crop(rectangle).save(stage / 'modeling_events_detail.png')
                provenance['derived_images'] = [{
                    'file': 'modeling_events_detail.png', 'source_file': 'modeling_changes.png',
                    'operation': 'crop only; no pixel edits', 'rectangle': rectangle,
                }]
                event_text = js('return document.getElementById("changeEvents").innerText')
                assert '#' in event_text and not TIME_DISPLAY.search(event_text)
                provenance['event_list_check'] = {'result': 'passed', 'text': event_text}
                # Exercise backward-compatible states containing event timestamps.
                # Restore actual live rendering before taking any other screenshots.
                injected = js('const s=' + json.dumps(state(name)) + ';'
                              's.changes.recent_events=[{event:"appeared",id:999,time:12.3}];'
                              'window.render(s);const text=document.getElementById("changeEvents").innerText;'
                              'return text')
                assert injected == '#999\u3000出现'
                js('window.render(' + json.dumps(state(name)) + ');return true')
                wait_for(lambda: js('return document.getElementById("changeEvents").innerText'),
                         lambda s: '#999' not in s)
                provenance['legacy_event_time_display_check'] = 'passed'
            command(name, 'record')
            final = wait_for(lambda: state(name), lambda s: not s.get('recording') and s.get('last_output'))
            recording = Path(final['last_output'])
            assert str(recording) == recordings[name]
            summary = json.loads((recording / 'summary.json').read_text())
            assert summary['recorded_frames'] >= 20 and summary['error'] is None
            for required in final['environment']['required_artifacts']:
                assert (recording / required).is_file(), required
            with (recording / 'telemetry.jsonl').open() as stream:
                for line in stream:
                    logged = json.loads(line)
                    assert 'time' not in logged and 'rtf' not in logged
                    for event in (logged.get('changes') or {}).get('recent_events', []):
                        assert 'time' not in event
            shutil.copy2(recording / 'preview.jpg', stage / ('preview_' + name + '.jpg'))
            if name == 'modeling':
                image = cv2.imread(str(recording / 'map.png'))
                assert image is not None and float(image.std()) > 1
                shutil.copy2(recording / 'map.png', stage / 'map_modeling.png')
            video = cv2.VideoCapture(str(recording / 'demo.mp4'))
            frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            video.release()
            assert frames == summary['recorded_frames']
            provenance['instances'][name]['recording'] = {
                'directory': str(recording), 'summary': summary,
                'video_frames_match_telemetry': True, 'telemetry_time_check': 'passed',
            }
            command(name, 'pause')
            wait_for(lambda: state(name), lambda s: s['status'] == 'paused')
        unchanged()
        provenance['artifacts_sha256'] = {
            p.name: sha(p) for p in stage.iterdir() if p.suffix in ('.png', '.jpg')
        }
        (stage / '代码与页面核对记录.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
        OUT.mkdir(parents=True, exist_ok=True)
        for path in stage.iterdir():
            shutil.copy2(path, OUT / path.name)
        print('Saved verified screenshots to ' + str(OUT), flush=True)
    finally:
        if session:
            try:
                wd('DELETE', '/session/' + session)
            except Exception:
                pass
        if driver is not None and driver.poll() is None:
            driver.terminate()
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in ([driver] if driver is not None else []) + processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for log in logs:
            log.close()


if __name__ == '__main__':
    main()
