"""Fine-tune ArTST v2 (SpeechT5) for Egyptian Arabic ASR.

Follows the paper's downstream recipe at course scale: start from the released ArTST v2
MGB-2 ASR checkpoint, Adam(W) with a tri-stage LR schedule (peak 3e-5; the paper's 6e-5 destabilized training, see README), freeze the
convolutional feature encoder, validate with WER on dev, early-stop, keep the best checkpoint.

Example
  python src/train.py --data data --out artst-egy-best
  python src/train.py --data data --out pilot --pilot     # quick pipeline test
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import (EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          SpeechT5ForSpeechToText, SpeechT5Processor, set_seed)
from transformers.trainer_pt_utils import LengthGroupedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MAX_GEN, ASRDataset, make_collator, score  # noqa: E402


class GroupedTrainer(Seq2SeqTrainer):
    """Batches clips of similar duration together -> less padding, faster, lower memory."""

    def _get_train_sampler(self, *args, **kwargs):
        return LengthGroupedSampler(self.args.train_batch_size * self.args.gradient_accumulation_steps,
                                    lengths=self.train_dataset.lengths)


def tri_stage(total_steps, warmup=0.1, hold=0.4, final_scale=0.05):
    """LR multiplier: linear warmup -> constant -> exponential decay to final_scale."""
    w, h = int(warmup * total_steps), int(hold * total_steps)

    def fn(step):
        if step < w:
            return (step + 1) / max(1, w)
        if step < w + h:
            return 1.0
        return final_scale ** ((step - w - h) / max(1, total_steps - w - h))

    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with manifests/ and audio/")
    ap.add_argument("--model", default="MBZUAI/artst_asr_v2")
    ap.add_argument("--out", default="artst-egy-best", help="where the best model is saved")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--patience", type=int, default=5, help="early stopping (evaluations without improvement)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pilot", action="store_true", help="100 steps on 400 clips to test the pipeline")
    args = ap.parse_args()

    set_seed(args.seed)
    processor = SpeechT5Processor.from_pretrained(args.model)
    tok = processor.tokenizer

    train_df = pd.read_csv(f"{args.data}/manifests/train.csv")
    dev_df = pd.read_csv(f"{args.data}/manifests/dev.csv")
    if args.pilot:
        train_df, dev_df = train_df.sample(400, random_state=args.seed), dev_df.head(20)
    train_ds = ASRDataset(train_df, args.data, tok, train=True)
    dev_ds = ASRDataset(dev_df, args.data, tok)
    print(f"train {len(train_ds)} clips ({train_df.duration.sum() / 3600:.2f} h) | dev {len(dev_ds)}")

    model = SpeechT5ForSpeechToText.from_pretrained(args.model)
    model.freeze_feature_encoder()

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = 100 if args.pilot else steps_per_epoch * args.epochs
    eval_steps = 50 if args.pilot else steps_per_epoch // 2
    print(f"steps/epoch {steps_per_epoch} | total steps {total_steps}")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, tri_stage(total_steps))

    def compute_metrics(p):
        pred = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        pred = np.where(pred != -100, pred, tok.pad_token_id)
        lab = np.where(p.label_ids != -100, p.label_ids, tok.pad_token_id)
        return score(tok.batch_decode(lab, skip_special_tokens=True),
                     tok.batch_decode(pred, skip_special_tokens=True))

    targs = Seq2SeqTrainingArguments(
        output_dir=f"{args.out}_ckpt",
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=8,
        gradient_accumulation_steps=args.grad_accum, max_steps=total_steps,
        eval_strategy="steps", eval_steps=eval_steps,
        save_strategy="steps", save_steps=eval_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
        predict_with_generate=True, generation_max_length=MAX_GEN, generation_num_beams=1,
        fp16=torch.cuda.is_available(), logging_steps=10 if args.pilot else 50, report_to="none",
        remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=2, seed=args.seed,
    )
    trainer = GroupedTrainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=make_collator(processor), compute_metrics=compute_metrics,
        optimizers=(optimizer, scheduler),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    trainer.train()

    trainer.model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    with open(f"{args.out}/training_log.json", "w") as f:
        json.dump({"config": vars(args), "best_checkpoint": trainer.state.best_model_checkpoint,
                   "log_history": trainer.state.log_history}, f, indent=2)
    print("Best model saved to", args.out)


if __name__ == "__main__":
    main()

