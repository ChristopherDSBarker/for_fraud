"""Track the course handout as an external reference to the ZIPs."""
import hashlib
import json
import re
from pathlib import Path

HANDOUT = 'reference/CS_Accounting_Project_Handoutv2.pdf'
HANDOUT_COPIES = frozenset({HANDOUT, 'read-only/CS_Accounting_Project_Handoutv2.pdf'})


def is_handout_pdf(name):
    path = Path(name)
    return path.suffix.lower() == '.pdf' and 'handout' in path.stem.lower()


def handout_digest(project, name=HANDOUT):
    project = Path(project)
    path = project / name
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest_path = project / 'submission/Repository_Manifest.json'
    manifest = json.loads(manifest_path.read_text())
    digest = manifest.get('external_references', {}).get(name)
    if (name not in HANDOUT_COPIES or not isinstance(digest, str)
            or not re.fullmatch(r'[0-9a-f]{64}', digest)
            or digest != manifest.get('requirements_sha256')):
        raise FileNotFoundError(f'No handout file or external fingerprint for {name}')
    return digest
