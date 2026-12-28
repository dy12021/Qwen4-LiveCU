"""Filter desktop modes before initializing the audio tower or the GPUs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'livecu_config.json').read_text('utf8'))
SENSE = ('posterior.npz', 'sense-tokens.txt', 'sensevoice-small.int8.onnx')


def installed_modes(folder=ROOT / 'models'):
    """Only offer complete installations. Use scripts/fetch.py --verify for SHA-256."""
    result = []
    if (folder / 'qwen3-aut.safetensors').is_file():
        for mode, row in CONFIG['modes'].items():
            assets = [row[k] for k in ('projector', 'gate', 'targets') if row[k]]
            if all((folder / name).is_file() and
                   (folder / name).stat().st_size == CONFIG['files'][name]['bytes']
                   for name in assets):
                result.append(mode)
    if all((folder / name).is_file() for name in SENSE):
        result.append('free')
    return tuple(result)
