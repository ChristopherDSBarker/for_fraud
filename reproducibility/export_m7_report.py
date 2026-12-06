"""Export the integrated manuscript from M7 notebook cells, never from Markdown guides.

The faculty PDF remains the assignment authority. M7 contains the study narrative.
Use a new output directory; this utility does not train or score models.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]


def report_blocks(notebook):
    blocks = []
    for cell in notebook['cells']:
        kind = cell['metadata'].get('report_kind')
        if not kind:
            continue
        text = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if kind == 'heading':
            blocks.append({'kind': kind, 'level': cell['metadata']['report_level'],
                           'text': text.lstrip('#').strip()})
        elif kind == 'paragraph':
            blocks.append({'kind': kind, 'text': text})
        else:
            lines = [line for line in text.splitlines() if line.startswith('|')]
            values = [[v.strip() for v in line.strip().strip('|').split('|')] for line in lines]
            blocks.append({'kind': 'table', 'headers': values[0], 'rows': values[2:],
                           'widths': cell['metadata'].get('report_widths')})
    if not blocks:
        raise ValueError('M7 has no manuscript cells')
    return blocks


def main(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    notebook = json.loads((PROJECT / 'write_up/Milestone_7_Integrated_Defense.ipynb').read_text())
    content = out / 'generated_report_content.json'
    content.write_text(json.dumps(report_blocks(notebook), ensure_ascii=False, indent=2)+'\n')
    subprocess.run([sys.executable,
                    str(PROJECT / 'revision_20261117/content_revision_20261118/render_report.py'),
                    '--content', str(content), '--docx', str(out / 'Integrated_Project_Report.docx')],
                   check=True)
    print('Manuscript exported from Milestone 7. Review the rendered report before packaging.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
