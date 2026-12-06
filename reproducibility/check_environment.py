"""Report the runtime against the preserved modeling pins; never load a model.

Use --strict before verifying pickle-based frozen releases. The competition
server is a different runtime and is not certified by this local check.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

PROJECT = Path(__file__).resolve().parents[1]

def inspect():
    packages = []
    for line in (PROJECT / 'requirements-continuation.txt').read_text().splitlines():
        if '==' not in line or line.lstrip().startswith('#'):
            continue
        name, expected = line.strip().split('==', 1)
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        packages.append({'package': name, 'expected': expected, 'actual': actual,
                         'matches': actual == expected})
    return {'executable': sys.executable, 'python': platform.python_version(),
            'scope': 'Local frozen-artifact environment; not server compatibility',
            'packages': packages, 'all_pins_match': all(p['matches'] for p in packages)}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    result = inspect()
    print(json.dumps(result, indent=2))
    if args.strict and not result['all_pins_match']:
        raise SystemExit('Runtime differs from frozen-artifact pins; use the reference environment.')
