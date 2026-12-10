"""Convert a py-percent script into an executed .ipynb.
Usage: python build/nbbuild.py src.py out.ipynb [--no-exec]
Cells: '# %% [markdown]' followed by a triple-quoted string -> markdown cell;
       '# %%' -> code cell.
"""
import sys, re, nbformat, subprocess, os
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

src, out = sys.argv[1], sys.argv[2]
text = open(src, encoding='utf-8').read()
parts = re.split(r'^# %%(.*)$', text, flags=re.M)
cells = []
# parts: [pre, tag1, body1, tag2, body2, ...]
for i in range(1, len(parts), 2):
    tag, body = parts[i].strip(), parts[i+1].strip('\n')
    if 'markdown' in tag:
        m = re.match(r'^\s*(?:r)?"""(.*)"""\s*$', body, flags=re.S)
        cells.append(new_markdown_cell(m.group(1).strip('\n') if m else body))
    else:
        if body.strip():
            cells.append(new_code_cell(body))
nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}})
nbformat.write(nb, out)
print('wrote', out, len(cells), 'cells')
if '--no-exec' not in sys.argv:
    r = subprocess.run([sys.executable, '-m', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
                        '--ExecutePreprocessor.timeout=3600', out], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-4000:])
    sys.exit(r.returncode)
