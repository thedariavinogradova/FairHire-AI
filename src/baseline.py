"""Train-only lexical and contextual token baselines for JABD v2."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, classification_report

GENDER = ['Masculine Coded', 'Feminine Coded', 'Explicit Marking of Sex', 'Generic He', 'Generic She']
OTHER = ['Religion Related', 'Religion', 'Disability Related', 'Disability', 'Nationality Related', 'Ethnic Related', 'Age Related', 'Old Coded', 'Young Coded']
def key(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())
MAPPING = {key(x): x for x in GENDER}
OTHER_KEYS = {key(x) for x in OTHER}
TAGS = [f'{p}-{c}' for c in GENDER for p in ('B','I')]

def normalize(tag):
    if tag == 'O': return 'O'
    m = re.match(r'^([BI])[-_ ](.+)$', tag, re.I)
    if not m: raise ValueError(f'Unexpected BIO tag: {tag!r}')
    p, c = m.groups(); k = key(c)
    if k in MAPPING: return p.upper() + '-' + MAPPING[k]
    if k in OTHER_KEYS: return 'O'
    raise ValueError(f'Unknown class: {tag!r}; inspect source taxonomy before mapping')

def load(path):
    df = pd.read_csv(path, dtype={'job_id':str, 'phrase_id':str})
    if df[['job_id','phrase_id']].isna().any().any() or df.phrase_id.duplicated().any():
        raise ValueError('Missing or duplicated identifiers')
    rows = []
    for r in df.itertuples(index=False):
        t, y = json.loads(r.tokens), json.loads(r.labels)
        if not isinstance(t,list) or not isinstance(y,list) or len(t)!=len(y) or not t:
            raise ValueError(f'Invalid token alignment: {r.phrase_id}')
        rows.append((r.job_id, r.phrase_id, t, [normalize(x) for x in y]))
    return rows

def verify_disjoint(parts):
    for i, a in enumerate(parts):
        for b in parts[i+1:]:
            assert not ({r[0] for r in a} & {r[0] for r in b}), 'Advertisement leakage'
            assert not ({r[1] for r in a} & {r[1] for r in b}), 'Phrase leakage'

def features(tokens, i):
    w = tokens[i].lower()
    f = {'word='+w:1, 'prefix='+w[:3]:1, 'suffix='+w[-3:]:1, 'length': min(len(w),20)/20}
    for d in (-2,-1,1,2):
        j=i+d
        f[f'ctx{d}='+(tokens[j].lower() if 0<=j<len(tokens) else '<boundary>')]=1
    return f

def flatten(rows):
    x, y = [], []
    for _,_,t,l in rows:
        x.extend(features(t,i) for i in range(len(t))); y.extend(l)
    return x,y

def category(tag): return tag[2:] if tag!='O' else 'O'

def spans(labels):
    result=set(); start=None; active=None
    for i, tag in enumerate(list(labels)+['O']):
        c=category(tag)
        if active is not None and (tag=='O' or tag.startswith('B-') or c!=active):
            result.add((start,i,active)); start=active=None
        if tag!='O' and active is None: start,active=i,c
    return result

def metrics(rows,pred):
    gold=[x for r in rows for x in r[3]]
    assert len(gold)==len(pred)
    g,p=list(map(category,gold)),list(map(category,pred))
    out={}
    for avg in ('micro','macro'):
        a,b,c,_=precision_recall_fscore_support(g,p,labels=GENDER,average=avg,zero_division=0)
        out[avg]={'precision':a,'recall':b,'f1':c}
    out['per_class']=classification_report(g,p,labels=GENDER,output_dict=True,zero_division=0)
    out['implicit_macro_f1']=sum(out['per_class'][x]['f1-score'] for x in GENDER[:2])/2
    tp=fp=fn=offset=0
    for row in rows:
        n=len(row[3]); a=spans(row[3]); b=spans(pred[offset:offset+n]); offset+=n
        tp+=len(a&b); fp+=len(b-a); fn+=len(a-b)
    out['exact_span_micro_f1']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
    return out

def run(train, target):
    lex=defaultdict(Counter)
    for _,_,t,y in train:
        for w,l in zip(t,y): lex[w.lower()][l]+=1
    lookup={w: sorted(c, key=lambda x:(-c[x], x!='O', x))[0] for w,c in lex.items()}
    p=[lookup.get(w.lower(),'O') for r in target for w in r[2]]
    result={'train_lexicon':metrics(target,p)}
    xt,yt=flatten(train); xv,_=flatten(target)
    vec=DictVectorizer(); xt=vec.fit_transform(xt); xv=vec.transform(xv)
    for name, weight in [('context_logreg',None),('context_logreg_balanced','balanced')]:
        model=LogisticRegression(max_iter=300,solver='saga',class_weight=weight,random_state=123)
        model.fit(xt,yt); result[name]=metrics(target,model.predict(xv).tolist())
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--splits',type=Path,default=Path('splits')); ap.add_argument('--evaluate',choices=['validation','test'],default='validation'); ap.add_argument('--out',type=Path,default=Path('results/validation.json')); a=ap.parse_args()
    train, val, test=[load(a.splits/f'{n}.csv') for n in ('train','validation','test')]
    verify_disjoint([train,val,test]); target=val if a.evaluate=='validation' else test
    result={'split':a.evaluate,'models':run(train,target)}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2)); print(json.dumps({k:v['macro']['f1'] for k,v in result['models'].items()},indent=2))
if __name__=='__main__': main()
