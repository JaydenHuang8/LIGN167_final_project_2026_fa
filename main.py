import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

MODELS = {
    "tiny": ("google/bert_uncased_L-2_H-128_A-2", "30b0a37ccaaa32f332884b96992754e246e48c5f"),
    "small": ("google/bert_uncased_L-4_H-512_A-8", "606e4d55252882ac25ba1f1d1a182075830f5a90"),
    "base": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
}
OLD_CSV = Path("data/AI_Human.csv")
NEW_CSV = Path("data/data_for_preprocessing.csv")


def load_csv(path, label_column, *, text_column="text", with_source=False):
    columns = [text_column, label_column]
    if with_source:
        columns.append("source")
    frame = pd.read_csv(path, usecols=columns, dtype="string", keep_default_na=False)
    if label_column == "Author":
        labels = frame[label_column].str.strip().str.casefold().map({"human": 0, "ai": 1})
    else:
        labels = pd.to_numeric(frame[label_column], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{path}: invalid labels in {label_column}; expected 0/1 or Human/AI")
    frame = frame.drop(columns=label_column).rename(columns={text_column: "text"})
    frame["label"] = labels.astype("int64")
    frame["text"] = frame["text"].str.strip()
    frame = frame[frame["text"].ne("")].copy()
    frame["text_key"] = frame["text"].map(
        lambda value: hashlib.sha256(" ".join(value.casefold().split()).encode("utf-8")).hexdigest()
    )
    label_counts = frame.groupby("text_key", sort=False)["label"].transform("nunique")
    return frame[label_counts.eq(1)].drop_duplicates("text_key")


def load_external_csv(path):
    columns = set(pd.read_csv(path, nrows=0).columns)
    if {"text", "label", "source"} <= columns:
        return load_csv(path, "label", with_source=True)
    if {"Text", "Author"} <= columns:
        return load_csv(path, "Author", text_column="Text")
    raise ValueError(f"{path}: expected text,label,source or Text,Author columns")


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def tokenize(frame, tokenizer, max_length):
    dataset = Dataset.from_dict({"text": frame["text"].tolist(), "labels": frame["label"].tolist()})
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        batch_size=256,
        remove_columns=["text"],
    )


def metrics(labels, predictions):
    return {
        "samples": len(labels),
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0),
        "ai_precision": precision_score(labels, predictions, zero_division=0),
        "ai_recall": recall_score(labels, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def predictions(output):
    return output.predictions.argmax(axis=1)


def predict_checkpoint(checkpoint, rows, run_dir, *, cpu, batch_size, max_length):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        args=TrainingArguments(
            output_dir=str(run_dir), use_cpu=cpu, per_device_eval_batch_size=batch_size, report_to="none"
        ),
    )
    return trainer.predict(tokenize(rows, tokenizer, max_length))


def train(args):
    old_data = load_csv(args.old_csv, "generated")
    data = old_data
    if args.limit is not None and args.limit < len(old_data):
        data, _ = train_test_split(
            old_data, train_size=args.limit, stratify=old_data["label"], random_state=args.seed
        )
    train_rows, held_out = train_test_split(
        data, test_size=0.2, stratify=data["label"], random_state=args.seed
    )
    validation_rows, test_rows = train_test_split(
        held_out, test_size=0.5, stratify=held_out["label"], random_state=args.seed
    )

    model_id, revision = MODELS[args.model]
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, id2label={0: "human", 1: "ai"}, label2id={"human": 0, "ai": 1}
    )
    args.run_dir.mkdir(parents=True, exist_ok=False)
    training_args = TrainingArguments(
        output_dir=str(args.run_dir / "checkpoints"),
        use_cpu=args.cpu,
        seed=args.seed,
        data_seed=args.seed,
        full_determinism=True,
        num_train_epochs=args.epochs,
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="best",
        save_only_model=True,
        save_total_limit=1,
        metric_for_best_model="macro_f1",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        train_dataset=tokenize(train_rows, tokenizer, args.max_length),
        eval_dataset=tokenize(validation_rows, tokenizer, args.max_length),
        compute_metrics=lambda output: metrics(output.label_ids, predictions(output)),
    )
    trainer.train()
    best_checkpoint = Path(trainer.state.best_model_checkpoint)
    best_metric = trainer.state.best_metric
    del trainer, model
    # from_pretrained restores legacy LayerNorm names in the saved BERT-Base weights.
    test_output = predict_checkpoint(
        best_checkpoint, test_rows, args.run_dir,
        cpu=args.cpu, batch_size=args.batch_size, max_length=args.max_length,
    )
    write_json(args.run_dir / "metrics_2023_24.json", metrics(test_output.label_ids, predictions(test_output)))
    write_json(
        args.run_dir / "run.json",
        {
            "model": model_id,
            "revision": revision,
            "checkpoint": best_checkpoint.relative_to(args.run_dir).as_posix(),
            "old_csv_sha256": file_hash(args.old_csv),
            "old_rows_after_cleaning": len(old_data),
            "split_sizes": {"train": len(train_rows), "validation": len(validation_rows), "test": len(test_rows)},
            "seed": args.seed,
            "max_length": args.max_length,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": training_args.learning_rate,
            "limit": args.limit,
            "best_validation_macro_f1": best_metric,
        },
    )


def evaluate(args):
    run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    if file_hash(args.old_csv) != run["old_csv_sha256"]:
        raise ValueError("The 2023-24 CSV must match the one recorded in run.json")
    old_data = load_csv(args.old_csv, "generated")
    external = load_external_csv(args.new_csv)
    rows = external[~external["text_key"].isin(old_data["text_key"])]
    if rows["label"].nunique() != 2:
        raise ValueError("The 2026 evaluation set must contain both classes after cleaning and overlap removal")

    output = predict_checkpoint(
        args.run_dir / run["checkpoint"], rows, args.run_dir,
        cpu=args.cpu, batch_size=run["batch_size"], max_length=run["max_length"],
    )
    predicted = predictions(output)
    result = metrics(output.label_ids, predicted)
    result["csv_sha256"] = file_hash(args.new_csv)
    result["rows_after_cleaning"] = len(external)
    result["excluded_old_overlap"] = len(external) - len(rows)
    result["by_source"] = None
    if "source" in rows:
        scored = rows.assign(correct=predicted == output.label_ids)
        result["by_source"] = {
            source: {
                "samples": len(group),
                "ai_samples": int(group["label"].sum()),
                "accuracy": float(group["correct"].mean()),
            }
            for source, group in scored.groupby("source")
        }
    write_json(args.run_dir / "metrics_2026.json", result)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate local BERT text detectors.")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train and test on 2023-24 data")
    eval_parser = commands.add_parser("evaluate", help="evaluate a saved model on 2026 data")
    for command in (train_parser, eval_parser):
        command.add_argument("--old-csv", type=Path, default=OLD_CSV)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--cpu", action="store_true")
    train_parser.add_argument("--model", choices=MODELS, default="tiny")
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--epochs", type=positive_int, default=3)
    train_parser.add_argument("--batch-size", type=positive_int, default=16)
    train_parser.add_argument("--max-length", type=positive_int, choices=range(1, 513), metavar="1-512", default=256)
    train_parser.add_argument("--limit", type=positive_int, help="stratified sample size for a smaller run")
    eval_parser.add_argument("--new-csv", type=Path, default=NEW_CSV)
    train_parser.set_defaults(run=train)
    eval_parser.set_defaults(run=evaluate)
    args = parser.parse_args()
    try:
        args.run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
