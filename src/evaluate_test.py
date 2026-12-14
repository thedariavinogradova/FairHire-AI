
import json
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments
)

from baseline import load, metrics, verify_disjoint
from train_transformer import (
    encode_rows,
    predictions_for_rows
)

train = load(Path("splits/train.csv"))
val = load(Path("splits/validation.csv"))
test = load(Path("splits/test.csv"))

verify_disjoint([train, val, test])

print("Test sentences:", len(test))

results = {"split": "test", "models": {}}

for name in ["albert", "deberta", "fairhire", "fairhire_v2"]:

    print("\nEvaluating:", name, flush=True)

    path = Path("models") / name / "best"

    tokenizer = AutoTokenizer.from_pretrained(
        str(path), use_fast=True
    )

    model = AutoModelForTokenClassification.from_pretrained(
        str(path)
    )

    max_length = min(
        512,
        model.config.max_position_embeddings,
        tokenizer.model_max_length
    )

    data = encode_rows(test, tokenizer, max_length)

    args = TrainingArguments(
        output_dir=f"models/{name}/evaluation",
        per_device_eval_batch_size=8,
        fp16=torch.cuda.is_available(),
        report_to="none",
        eval_accumulation_steps=16
    )

    trainer = Trainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(
            tokenizer, pad_to_multiple_of=8
        ),
        preprocess_logits_for_metrics=lambda logits, labels:
            logits.argmax(dim=-1)
    )

    prediction = trainer.predict(data)

    pred = predictions_for_rows(
        test,
        prediction.predictions,
        prediction.label_ids
    )

    scores = metrics(test, pred)

    results["models"][name] = scores

    Path("results/transformer_test.json").write_text(
        json.dumps(results, indent=2)
    )

    print("Macro-F1:", scores["macro"]["f1"])

    del trainer, model, prediction
    torch.cuda.empty_cache()

print("\nTest evaluation completed!")
