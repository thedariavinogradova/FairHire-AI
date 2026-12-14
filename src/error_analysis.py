"""Local qualitative inspection of the frozen DeBERTa checkpoint (no tuning)."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import torch
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, Trainer, TrainingArguments)
from baseline import load, verify_disjoint, category, GENDER
from train_transformer import encode_rows, predictions_for_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='models/deberta/best')
    p.add_argument('--output', default='private/error_examples.csv')
    p.add_argument('--max-per-type', type=int, default=5)
    a = p.parse_args()
    train, val, test = [load(Path('splits') / f'{s}.csv') for s in ('train','validation','test')]
    verify_disjoint([train,val,test])
    tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(a.checkpoint)
    limit = min(512, model.config.max_position_embeddings, tokenizer.model_max_length)
    trainer = Trainer(model=model, args=TrainingArguments(output_dir='private/eval',
        per_device_eval_batch_size=8, fp16=torch.cuda.is_available(), report_to='none',
        eval_accumulation_steps=16), processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
        preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(dim=-1))
    prediction = trainer.predict(encode_rows(test,tokenizer,limit))
    pred = predictions_for_rows(test,prediction.predictions,prediction.label_ids)
    counts, examples = Counter(), []
    used = Counter(); offset = 0
    for job, phrase, words, gold in test:
        predicted = pred[offset:offset+len(words)]; offset += len(words)
        for i, (g,p) in enumerate(zip(gold,predicted)):
            gc,pc = category(g),category(p)
            if gc == pc: continue
            kind = 'missed' if pc == 'O' else ('spurious' if gc == 'O' else 'wrong_category')
            k = (kind,gc,pc); counts[k]+=1
            if used[k] < a.max_per_type:
                examples.append([job,phrase,i,words[i],g,p,' '.join(words[max(0,i-5):i+6]),kind]); used[k]+=1
    dest = Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['job_id','phrase_id','token_index','token','gold','predicted','context','error_type']); writer.writerows(examples)
    for (kind,g,p),n in counts.most_common(): print(f'{kind}: {g} -> {p}: {n}')
    print(f'Private review file: {dest} ({len(examples)} examples). Do not publish raw contexts.')

if __name__ == '__main__': main()
