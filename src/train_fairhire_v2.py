"""FairHire: fine-tune a transformer using the same BIO labels and metrics as baseline.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, Trainer,
                          TrainingArguments, set_seed)
from baseline import TAGS, load, metrics, verify_disjoint

LABELS = ['O'] + TAGS
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = dict(enumerate(LABELS))


def encode_rows(rows, tokenizer, max_length):
    """Use one supervised subword per original token, never discard words."""
    encoded = []

    def add(words, labels):
        def tokenize(ws):
            return tokenizer(ws, is_split_into_words=True, truncation=False,
                             return_attention_mask=True, verbose=False)
        enc = tokenize(words)
        present = set(enc.word_ids()) - {None}
        if present != set(range(len(words))):
            # Some normalizers discard isolated punctuation/control/empty tokens.
            words = [w if i in present else tokenizer.unk_token
                     for i, w in enumerate(words)]
            enc = tokenize(words)
            if set(enc.word_ids()) - {None} != set(range(len(words))):
                raise ValueError('Tokenizer did not preserve all original word IDs')
        if len(enc['input_ids']) > max_length:
            if len(words) == 1:
                raise ValueError('Single token exceeds model maximum length')
            mid = len(words) // 2
            add(words[:mid], labels[:mid])
            add(words[mid:], labels[mid:])
            return
        seen = set()
        aligned = []
        for word_id in enc.word_ids():
            if word_id is None or word_id in seen:
                aligned.append(-100)
            else:
                aligned.append(LABEL_TO_ID[labels[word_id]])
                seen.add(word_id)
        assert len(seen) == len(words)
        encoded.append({**dict(enc), 'labels': aligned})

    for _, _, words, labels in rows:
        add(words, labels)
    observed = [i for e in encoded for i in e['labels'] if i != -100]
    expected = [LABEL_TO_ID[tag] for r in rows for tag in r[3]]
    assert observed == expected, 'Original token label alignment changed'
    return encoded


def predictions_for_rows(rows, prediction_ids, label_ids):
    mask = label_ids != -100
    expected = [LABEL_TO_ID[tag] for r in rows for tag in r[3]]
    assert label_ids[mask].tolist() == expected, 'Evaluation order/alignment changed'
    return [ID_TO_LABEL[int(i)] for i in prediction_ids[mask]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='albert/albert-base-v2')
    parser.add_argument('--name', default='albert')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU is unavailable. Switch Colab to GPU before training.')
    set_seed(args.seed)
    train, val = [load(Path('splits') / f'{s}.csv') for s in ('train', 'validation')]
    verify_disjoint([train, val])
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    assert tokenizer.is_fast, 'A fast tokenizer is required for word alignment'
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID)
    max_length = min(512, model.config.max_position_embeddings, tokenizer.model_max_length)
    train_data = encode_rows(train, tokenizer, max_length)
    val_data = encode_rows(val, tokenizer, max_length)
    print(f'Train: {len(train)} phrases; validation: {len(val)} phrases', flush=True)
    print(f'GPU: {torch.cuda.get_device_name(0)}; max length: {max_length}', flush=True)


    from collections import Counter

    counts = Counter(
        tag for row in train for tag in row[3]
    )

    reference = max(counts[tag] for tag in TAGS)

    class_weights = [
        1.0 if tag == "O" else min(
            1.3,
            1.05 * (reference / max(counts[tag], 1)) ** 0.25
        )
        for tag in LABELS
    ]

    weights = torch.tensor(
        class_weights, dtype=torch.float32
    )

    args.class_weights = dict(zip(LABELS, class_weights))

    print("Controlled class weights:")
    for tag, weight in zip(LABELS, class_weights):
        print(f"{tag}: {weight:.4f}")

    def weighted_compute_loss(
        outputs, labels, num_items_in_batch=None
    ):
        logits = outputs.logits.float()

        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, len(LABELS)),
            labels.reshape(-1),
            weight=weights.to(logits.device),
            ignore_index=-100
        )

    def preprocess_logits(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits.argmax(dim=-1)

    def score(p):
        pred = predictions_for_rows(val, p.predictions, p.label_ids)
        scores = metrics(val, pred)
        return {'macro_f1': scores['macro']['f1'],
                'micro_f1': scores['micro']['f1'],
                'implicit_macro_f1': scores['implicit_macro_f1'],
                'span_f1': scores['exact_span_micro_f1']}

    out = Path('models') / args.name
    config = TrainingArguments(
        output_dir=str(out), learning_rate=args.lr, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01, warmup_ratio=0.1, eval_strategy='epoch',
        save_strategy='epoch', save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model='macro_f1', greater_is_better=True,
        logging_steps=50, report_to='none', seed=args.seed, data_seed=args.seed,
        fp16=True, eval_accumulation_steps=16)
    trainer = Trainer(
        compute_loss_func=weighted_compute_loss,
        model=model, args=config, train_dataset=train_data, eval_dataset=val_data,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
        compute_metrics=score, preprocess_logits_for_metrics=preprocess_logits)
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    prediction = trainer.predict(val_data)
    pred = predictions_for_rows(val, prediction.predictions, prediction.label_ids)
    scores = metrics(val, pred)
    trainer.save_model(str(out / 'best'))
    tokenizer.save_pretrained(str(out / 'best'))
    dest = Path('results') / f'{args.name}_validation.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({
        'split': 'validation', 'models': {args.name: scores},
        'config': {**vars(args), 'max_length': max_length,
                   'transformers_version': transformers.__version__,
                   'torch_version': str(torch.__version__),
                   'model_revision': getattr(model.config, '_commit_hash', None),
                   'gpu': torch.cuda.get_device_name(0),
                   'train_phrases': len(train), 'validation_phrases': len(val),
                   'best_checkpoint': trainer.state.best_model_checkpoint},
        'history': trainer.state.log_history}, indent=2), encoding='utf-8')
    print(f'\nSaved: {dest}')
    print(json.dumps(score(prediction), indent=2))


if __name__ == '__main__':
    main()
