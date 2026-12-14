"""Convert a Claude Code session transcript (.jsonl) into one self-contained, offline HTML file."""
import base64
import html
import io
import json
import re
import sys
from datetime import datetime

from markdown_it import MarkdownIt
from PIL import Image

src, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
md = MarkdownIt('commonmark', {'html': False}).enable('table').enable('strikethrough')
MAX_TOOL_CHARS = 6000
IMG_MAX_PX = 1100

REMINDER = re.compile(r'<system-reminder>.*?</system-reminder>', re.S)
IDE_TAGS = re.compile(r'<(ide_opened_file|ide_selection)>.*?</\1>', re.S)
PASTE_TAG = re.compile(r'</?pasted_content[^>]*>')


def clean_user(text):
    text = REMINDER.sub('', text)
    text = IDE_TAGS.sub('', text)
    text = PASTE_TAG.sub('\n---\n', text)
    return text.strip()


def img_tag(block):
    srcd = block.get('source', {})
    if srcd.get('type') != 'base64':
        return ''
    try:
        im = Image.open(io.BytesIO(base64.b64decode(srcd['data'])))
        im.thumbnail((IMG_MAX_PX, IMG_MAX_PX))
        if im.mode not in ('RGB', 'L'):
            im = im.convert('RGB')
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=72)
        data = base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ''
    return f'<img loading="lazy" src="data:image/jpeg;base64,{data}" alt="figure">'


def short(s, n=MAX_TOOL_CHARS):
    s = s if isinstance(s, str) else json.dumps(s, indent=1, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f'\n… [{len(s) - n:,} more characters truncated]'


def tool_summary(name, inp):
    for key in ('description', 'file_path', 'command', 'query', 'pmids', 'prompt'):
        if key in inp:
            v = inp[key]
            v = v if isinstance(v, str) else json.dumps(v)
            return f'{name}: {v.splitlines()[0][:140] if v else ""}'
    return name


records = []
for line in open(src, encoding='utf-8'):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if r.get('type') in ('user', 'assistant') and not r.get('isSidechain'):
        records.append(r)

parts = []
pending_results = {}
n_user = 0
for r in records:
    msg = r.get('message') or {}
    content = msg.get('content')
    ts = r.get('timestamp', '')
    stamp = ts[:16].replace('T', ' ') if ts else ''
    blocks = [{'type': 'text', 'text': content}] if isinstance(content, str) else (content or [])
    if r['type'] == 'user' and ((r.get('origin') or {}).get('kind') == 'task-notification'):
        continue  # background-task notices, not typed by the user
    if r['type'] == 'user' and r.get('isMeta'):
        # harness-injected (pasted screenshot wrappers, skill text, image notes): keep only images
        imgs = [img_tag(b) for b in blocks if b.get('type') == 'image']
        if any(imgs):
            parts.append(f'<div class="attached">{"".join(imgs)}</div>')
        continue
    if r['type'] == 'user':
        texts, imgs = [], []
        for b in blocks:
            if b.get('type') == 'text':
                t = b['text']
                if r.get('isCompactSummary') or t.startswith('This session is being continued from a previous conversation'):
                    parts.append(f'<details class="summary"><summary>Context summary inserted when the conversation was compacted</summary>'
                                 f'<div class="md">{md.render(clean_user(t))}</div></details>')
                    continue
                t = clean_user(t)
                if t and not t.startswith('[Request interrupted'):
                    texts.append(t)
            elif b.get('type') == 'image':
                imgs.append(img_tag(b))
            elif b.get('type') == 'tool_result':
                res = b.get('content')
                rtxt, rimgs = [], []
                if isinstance(res, str):
                    rtxt.append(res)
                else:
                    for c in res or []:
                        if c.get('type') == 'text':
                            rtxt.append(c['text'])
                        elif c.get('type') == 'image':
                            rimgs.append(img_tag(c))
                body = html.escape(short(REMINDER.sub('', '\n'.join(rtxt)).strip()))
                err = ' error' if b.get('is_error') else ''
                html_res = (f'<div class="result{err}"><div class="label">result</div>'
                            + (f'<pre>{body}</pre>' if body else '') + ''.join(rimgs) + '</div>')
                idx = pending_results.pop(b.get('tool_use_id'), None)
                if idx is not None:  # attach the result inside its tool call
                    parts[idx] = parts[idx].replace('<!--RESULT-->', html_res + '<!--RESULT-->', 1)
                else:
                    parts.append(html_res)
        if texts or imgs:
            n_user += 1
            parts.append(f'<section class="msg user" id="u{n_user}"><div class="who">You <span class="ts">{stamp}</span></div>'
                         f'<div class="md">{md.render(chr(10).join(texts))}</div>{"".join(imgs)}</section>')
    else:
        for b in blocks:
            if b.get('type') == 'text' and b['text'].strip():
                parts.append(f'<section class="msg claude"><div class="who">Claude <span class="ts">{stamp}</span></div>'
                             f'<div class="md">{md.render(b["text"])}</div></section>')
            elif b.get('type') == 'tool_use':
                inp = b.get('input', {})
                summary = html.escape(tool_summary(b.get('name', 'tool'), inp))
                body = html.escape(short(inp))
                parts.append(f'<details class="tool"><summary>{summary}</summary><pre>{body}</pre><!--RESULT--></details>')
                pending_results[b['id']] = len(parts) - 1

toc = ''.join(
    f'<li><a href="#u{i}">{html.escape(re.sub(r"<[^>]+>", "", p.split("<div class=\"md\">", 1)[1])[:90].strip())}</a></li>'
    for i, p in ((int(re.search(r'id="u(\d+)"', p).group(1)), p) for p in parts if 'class="msg user"' in p))

page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>
:root {{ --bg:#fafaf8; --fg:#1f1f1f; --muted:#6b6b6b; --card:#ffffff; --user:#eef3fb; --line:#e3e3e0; --code:#f3f3f1; --err:#fbeaea; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17181a; --fg:#e8e8e6; --muted:#9a9a98; --card:#202124; --user:#1d2635; --line:#33353a; --code:#26282c; --err:#3a2224; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
.wrap {{ max-width: 980px; margin: 0 auto; padding: 24px 16px 80px; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }} .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
.controls {{ position: sticky; top: 0; background: var(--bg); padding: 8px 0; border-bottom: 1px solid var(--line); margin-bottom: 16px; z-index: 2; }}
button {{ font: inherit; font-size: 13px; padding: 4px 10px; border: 1px solid var(--line); background: var(--card); color: var(--fg); border-radius: 6px; cursor: pointer; margin-right: 6px; }}
nav details {{ margin-bottom: 18px; }} nav ol {{ font-size: 13px; padding-left: 22px; }} a {{ color: #3b6fb6; }}
.msg {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px; margin: 12px 0; overflow-wrap: anywhere; }}
.msg.user {{ background: var(--user); }} .who {{ font-weight: 600; font-size: 13px; margin-bottom: 4px; }} .ts {{ color: var(--muted); font-weight: 400; margin-left: 6px; }}
.md table {{ border-collapse: collapse; display: block; overflow-x: auto; font-size: 13.5px; }} .md th, .md td {{ border: 1px solid var(--line); padding: 4px 8px; }}
code {{ background: var(--code); padding: 1px 4px; border-radius: 4px; font-size: 90%; }}
pre {{ background: var(--code); padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; line-height: 1.4; white-space: pre-wrap; }}
details.tool {{ margin: 6px 0 6px 18px; font-size: 13px; }} details.tool > summary {{ color: var(--muted); cursor: pointer; }}
.result {{ border-left: 3px solid var(--line); padding-left: 10px; margin-top: 6px; }} .result.error {{ background: var(--err); }}
.label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }}
img {{ max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px; margin: 6px 0; display: block; }}
details.summary {{ margin: 12px 0; color: var(--muted); }}
@media print {{ .controls {{ display:none; }} details {{ open: true; }} }}
</style></head><body><div class="wrap">
<h1>{html.escape(title)}</h1>
<div class="meta">Exported {datetime.now().strftime("%Y-%m-%d %H:%M")} · {n_user} messages from you · commands and tool output are collapsed (click to expand)</div>
<div class="controls"><button onclick="document.querySelectorAll('details.tool').forEach(d=>d.open=true)">Expand all tool steps</button>
<button onclick="document.querySelectorAll('details.tool').forEach(d=>d.open=false)">Collapse all</button>
<button onclick="document.querySelectorAll('details.tool').forEach(d=>d.style.display=d.style.display?'':'none')">Hide/show tool steps</button></div>
<nav><details open><summary>Your messages ({n_user})</summary><ol>{toc}</ol></details></nav>
{"".join(parts)}
</div></body></html>'''
page = page.replace('<!--RESULT-->', '')
open(out, 'w', encoding='utf-8').write(page)
print(f'wrote {out}: {len(page) / 1e6:.1f} MB, {n_user} user messages, {len(parts)} blocks')
