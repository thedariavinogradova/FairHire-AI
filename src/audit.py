import argparse, json
from collections import Counter
from pathlib import Path
from baseline import load, verify_disjoint, spans, category

def main():
    p=argparse.ArgumentParser(); p.add_argument('--splits',type=Path,default=Path('splits')); a=p.parse_args()
    parts=[load(a.splits/f'{n}.csv') for n in ('train','validation','test')]; verify_disjoint(parts)
    # Do not expose test label distribution during development.
    for n, rows in zip(('train','validation'),parts[:2]):
        print(json.dumps({'split':n,'ads':len({r[0] for r in rows}),'sentences':len(rows),'tokens':sum(len(r[2]) for r in rows),'token_classes':dict(Counter(category(t) for r in rows for t in r[3])),'spans':dict(Counter(s[2] for r in rows for s in spans(r[3])))},indent=2))
    print('No overlapping job IDs or phrase IDs.')
if __name__=='__main__': main()
