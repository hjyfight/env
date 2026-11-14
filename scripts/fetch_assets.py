"""Download pinned, Git-blob-verified third-party simulation assets."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]

def main():
    manifest = json.loads((ROOT / 'assets/manifest.json').read_text())
    for item in manifest:
        dest = ROOT / item['destination']
        dest.parent.mkdir(parents=True, exist_ok=True)
        def valid():
            if not dest.exists():
                return False
            data = dest.read_bytes()
            return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == item['git_blob_sha1']
        if valid():
            continue
        temp = dest.with_suffix(dest.suffix + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '3', '--retry-all-errors', '--connect-timeout', '15', '--max-time', '180', item['url'], '-o', str(temp)], check=True)
        temp.replace(dest)
        if not valid():
            raise RuntimeError(f'Asset checksum mismatch: {dest}')
        print(f'Downloaded {dest.relative_to(ROOT)}', flush=True)

if __name__ == '__main__':
    main()
