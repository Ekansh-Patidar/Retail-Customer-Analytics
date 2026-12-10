"""Small HTML -> PDF report toolkit (Microsoft Edge headless does the printing)."""
import base64
import os
import subprocess
import pandas as pd

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.38; color: #1a1a1a; }
h1 { font-size: 20pt; margin: 0 0 4px 0; color: #10294d; }
h2 { font-size: 14.5pt; margin: 22px 0 6px 0; color: #10294d; border-bottom: 1.5px solid #10294d; padding-bottom: 2px; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 16px 0 4px 0; color: #1f3d6d; page-break-after: avoid; }
h4 { font-size: 11pt; margin: 12px 0 3px 0; page-break-after: avoid; }
p { margin: 5px 0 7px 0; text-align: justify; }
.meta { color: #555; margin-bottom: 14px; }
.cover { text-align: center; margin-top: 150px; }
.cover h1 { font-size: 26pt; }
.cover p { text-align: center; font-size: 12pt; }
table { border-collapse: collapse; margin: 8px auto 12px auto; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #b8c2d1; padding: 3px 7px; text-align: right; }
th { background: #e6ecf5; color: #10294d; text-align: center; }
td:first-child, th:first-child { text-align: left; }
caption { caption-side: bottom; font-size: 8.5pt; color: #444; padding-top: 4px; }
figure { margin: 10px auto 12px auto; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.8pt; color: #444; margin-top: 3px; text-align: center; }
.box { border: 1px solid #b8c2d1; background: #f6f8fb; padding: 8px 12px; margin: 10px 0; border-radius: 4px; page-break-inside: avoid; }
.ans { border-left: 3px solid #2e7d32; padding-left: 10px; margin: 8px 0; }
.small { font-size: 9pt; color: #333; }
.pb { page-break-before: always; }
ul, ol { margin: 4px 0 8px 0; padding-left: 22px; }
li { margin-bottom: 3px; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f1f3f6; padding: 0 3px; }
.two { display: flex; gap: 12px; }
.two > div { flex: 1; }
"""


def fig(path, caption="", width=None):
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.exists(full):
        return f'<div class="box small">[figure missing: {path}]</div>'
    data = base64.b64encode(open(full, "rb").read()).decode()
    ext = os.path.splitext(full)[1].lstrip(".").lower()
    style = f' style="width:{width}"' if width else ""
    return f'<figure><img src="data:image/{ext};base64,{data}"{style}><figcaption>{caption}</figcaption></figure>'


def table(df, caption="", fmt="{:.3f}", index=False):
    d = df.copy()
    if index:
        d = d.reset_index()
    def f(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else fmt.format(v)
        return str(v)
    rows = "".join("<tr>" + "".join(f"<td>{f(v)}</td>" for v in r) + "</tr>" for r in d.values.tolist())
    head = "".join(f"<th>{c}</th>" for c in d.columns)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f"<table>{cap}<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def html_doc(title, body, extra_css=""):
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}{extra_css}</style></head><body>{body}</body></html>"


def to_pdf(html_text, out_pdf, keep_html=True):
    out_pdf = out_pdf if os.path.isabs(out_pdf) else os.path.join(ROOT, out_pdf)
    html_path = os.path.splitext(out_pdf)[0] + ".html"
    html_path = os.path.join(ROOT, "build", os.path.basename(html_path))
    open(html_path, "w", encoding="utf-8").write(html_text)
    url = "file:///" + html_path.replace("\\", "/")
    cmd = [EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--run-all-compositor-stages-before-draw",
           "--virtual-time-budget=10000", f"--print-to-pdf={out_pdf}", url]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    ok = os.path.exists(out_pdf) and os.path.getsize(out_pdf) > 1000
    print(("PDF written: " if ok else "PDF FAILED: ") + out_pdf, "" if ok else r.stderr[-500:])
    if not keep_html and ok:
        os.remove(html_path)
    return ok


def pdf_pages(path):
    from pypdf import PdfReader
    return len(PdfReader(path).pages)
