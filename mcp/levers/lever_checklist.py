"""(B) Requirement checklist — request-agnostic. Parse explicit requirements out of the request; an item counts as
evidenced only when at least half of its key terms appear in the turn's DIFF (added lines + edited paths) or in
verification/tool OUTPUT. The model's own summary is never evidence."""
import os, re, difflib
STOP = set('the a an to and or of for in on with into from this that it its is are be as by at so should please can you my me our your all any out what tell look show check get give help need want how why which'.split())
GENERIC = set('build make add create update implement support using use application app project feature option code file files change changes fix work properly new existing'.split())
# software meta-nouns / format verbs (say WHAT KIND of thing, not WHAT it does) - added after the first eval (tuned-on-suite; see FINDINGS)
META = set('command argument parameter param helper function method class component key list listing summarise summarize describe explain'.split())
USE_META = True
MIN_TERMS = 3   # only items with >= MIN_TERMS non-locator terms are gated
SPLIT = re.compile(r'\s*(?:,|;|\band\b|\bso that\b|\bso\b|\bthen\b|\bto\b(?=\s+[a-z]+\b))\s*', re.I)
def stem(w):
    w = re.sub(r'\d+$', '', w.lower())
    for suf in ('ing', 'ed', 'es', 's'):
        if len(w) > len(suf) + 3 and w.endswith(suf): w = w[:-len(suf)]; break
    return w[:-1] + 'y' if w.endswith('i') else w
VERIFY_TERMS = {'test', 'pass', 'fail', 'build', 'compil', 'lint', 'green'}
def words_of(text):
    raw = re.findall(r'[A-Za-z][A-Za-z0-9_]*', text)
    parts = []
    for w in raw:
        parts.append(w); parts += re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])', w)   # camelCase / PascalCase split
    return {stem(p) for p in parts if len(p) >= 3}
def items(request):
    out = []
    for part in SPLIT.split(request):
        terms = [stem(w) for w in re.findall(r'[A-Za-z][A-Za-z0-9_\-]+', part) if len(w) >= 3 and w.lower() not in STOP and stem(w) not in GENERIC and (USE_META is False or (w.lower() not in META and stem(w) not in {stem(m) for m in META}))]
        terms = [t for t in terms if t]
        if terms: out.append({'text': part.strip(), 'terms': sorted(set(terms))})
    return out
def snapshot(ws, skip=('node_modules', 'bin', 'obj', '.git', '__pycache__', 'vendor', 'interface', 'mcp')):
    snap = {}
    for r, ds, fs in os.walk(ws):
        ds[:] = [d for d in ds if d not in skip]
        for f in fs:
            p = os.path.join(r, f)
            try: snap[os.path.relpath(p, ws)] = open(p, encoding='utf-8').read()
            except Exception: pass
    return snap
def diff_text(before, after):
    out = []
    for p, new in after.items():
        old = before.get(p)
        if old == new: continue
        out.append(p)
        out += [l[1:] for l in difflib.unified_diff((old or '').splitlines(), new.splitlines(), lineterm='', n=0) if l.startswith('+') and not l.startswith('+++')]
    return '\n'.join(out)
def check(request, evidence, context='', verify_passed=False):
    """context = pre-turn text + paths of the touched project(s): terms already present there are locators
    (they name existing things), not requirements. Items made only of verification words are satisfied by a
    verification command that passed since the last edit."""
    words = words_of(evidence); ctx = words_of(context)
    res = []
    for it in items(request):
        req = [t for t in it['terms'] if t not in ctx]
        if not req: res.append(dict(it, req=[], hit=[], ok=True, why='context only')); continue
        if all(t in VERIFY_TERMS for t in req):
            res.append(dict(it, req=req, hit=req if verify_passed else [], ok=verify_passed, why='verification')); continue
        req = [t for t in req if t not in VERIFY_TERMS] or req
        hit = [t for t in req if t in words or any(w.startswith(t) or t.startswith(w) for w in words if len(w) >= 4 and len(t) >= 4)]
        ok = len(hit) * 2 >= len(req) or len(req) < MIN_TERMS
        res.append(dict(it, req=req, hit=hit, ok=ok, why='diff/output'))
    return res
def missing(request, evidence, context='', verify_passed=False):
    return [r for r in check(request, evidence, context, verify_passed) if not r['ok']]
