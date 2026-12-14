"""Research-only display for a preprocessed English token sequence."""
import argparse
from html import escape
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from train_transformer import encode_rows, ID_TO_LABEL
from baseline import category


def render(tokens, checkpoint='models/deberta/best'):
    if not tokens: raise ValueError('Provide nonempty, lowercased, lemmatized English tokens.')
    tok=AutoTokenizer.from_pretrained(checkpoint,use_fast=True)
    model=AutoModelForTokenClassification.from_pretrained(checkpoint).eval()
    device='cuda' if torch.cuda.is_available() else 'cpu'; model.to(device)
    limit=min(512,model.config.max_position_embeddings,tok.model_max_length)
    encoded=encode_rows([('demo','demo',tokens,['O']*len(tokens))],tok,limit)
    predicted=[]
    with torch.inference_mode():
        for e in encoded:
            labels=e['labels']; x={k:torch.tensor([v],device=device) for k,v in e.items() if k!='labels'}
            ids=model(**x).logits.argmax(-1)[0].tolist()
            predicted.extend(ID_TO_LABEL[i] for i,l in zip(ids,labels) if l!=-100)
    assert len(predicted)==len(tokens)
    colors={'Masculine Coded':'#dce8f9','Feminine Coded':'#f1dff1','Explicit Marking of Sex':'#ffe1cf','Generic He':'#fbe8b6','Generic She':'#d4eee4'}
    parts=[]
    for token,label in zip(tokens,predicted):
        c=category(label)
        parts.append(escape(token) if c=='O' else f'<mark style="background:{colors[c]};color:#202124;padding:2px" title="{escape(c)}">{escape(token)}</mark><small> [{escape(c)}]</small>')
    return '<div style="font:16px/2 system-ui;max-width:900px"><h2>FairHire AI | Research demo</h2><p>Preprocessed English input. Flags are suggestions for human review, not legal determinations or candidate scores.</p><p>'+ ' '.join(parts)+'</p><p>Unmarked tokens are not certified neutral.</p></div>'

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('text'); p.add_argument('--out',default='private/demo.html'); a=p.parse_args()
    dest=Path(a.out); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text('<meta charset="utf-8">'+render(a.text.split()),encoding='utf-8'); print(dest)
