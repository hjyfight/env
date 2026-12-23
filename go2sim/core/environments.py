"""Independent validation profiles sharing the same core simulation engine."""
import json
from .world import ROOT, SCENES


def load_environment(name):
    if name not in ('fusion', 'modeling'):
        raise ValueError(f'Unknown environment: {name}')
    path = ROOT / 'environments' / name / 'environment.json'
    profile = json.loads(path.read_text())
    expected = 'fusion' if name == 'fusion' else 'mapping'
    if profile['id'] != name or profile['module'] != expected:
        raise ValueError(f'Invalid identity/module in {path}')
    if not profile['scenes'] or set(profile['scenes']) - set(SCENES):
        raise ValueError(f'Invalid scene list in {path}')
    return profile
