"""Generate an offline, reproducible report using only the standard library."""
from pathlib import Path
import json, math, statistics
ROOT = Path(__file__).resolve().parent

def summarize(record):
    if len(record['results']) != 12:
        raise ValueError('Expected twelve cases')
    rows = []
    for r in record['results']:
        if r['name'] not in ('linear','residual') or len(r['mkn'])!=3 or not all(type(v)==int and v>0 for v in r['mkn']):
            raise ValueError('Invalid workload')
        for a in r['us']:
            if len(a)!=60 or not all(math.isfinite(v) and v>0 for v in a):
                raise ValueError('Invalid latency samples')
        old,new,ref = map(statistics.median,r['us'])
        if not math.isclose(ref/new,r['vs_torch']) or not math.isclose(old/new,r['vs_old']):
            raise ValueError('Stale ratio')
        rows.append([r['name'],*r['mkn'],old,new,ref,r['max_abs'][1]])
    return sorted(rows,key=lambda r:(r[1],r[0]))

def render():
    data = {}
    for mode in ['metal','linux','repeat']:
        d=json.loads((ROOT/'large'/f'{mode}.json').read_text())
        data[mode]=dict(rows=summarize(d),version=d['torch'])
    keys=[{tuple(r[:4]) for r in d['rows']} for d in data.values()]
    if len(keys[0])!=12 or any(k!=keys[0] for k in keys):
        raise ValueError('Mismatched workloads')
    data['ecg']=json.loads((ROOT/'validation/ecg.json').read_text())
    template=(ROOT/'web/template.html').read_text()
    return template.replace('__DATA__',json.dumps(data,allow_nan=False).replace('<',r'\u003c'))

if __name__=='__main__':
    (ROOT/'index.html').write_text(render())
