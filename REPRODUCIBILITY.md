# Reproducibility record

## Reported final run

- Seed: `42`
- Initial checkpoint: `MBZUAI/artst_asr_v2`
- Fine-tuning checkpoint: `checkpoint-2442`
- Fine-tuning peak learning rate: `3e-5`
- Training duration: 6 epochs / 2,442 steps
- Effective batch size: 16
- Test data: 116 held-out MGB-3 clips / 0.81 h
- Training data: 10.09 h Egyptian speech
- Final test result (beam 4): WER 38.02%, CER 18.70%

The corresponding machine-readable artifacts are:

- `results/results_run2.json` - final metrics and training summary
- `results/log_history_run2.json` - development-metric and learning-rate history
- `results/test_predictions_run2.csv` - per-clip baseline and fine-tuned outputs
- `results/analysis_*` - error counts and subgroup analyses

## Data provenance policy

Raw audio and model weights are excluded from Git because of their size and source terms.
For every future training run, use immutable Hugging Face commit hashes with
`src/prepare_data.py --mgb3-revision <commit> --topup-revision <commit>`.
The script writes `data/manifests/provenance.json`, and every manifest row includes a
stable source-row ID. Archive that JSON file with the experiment result.

The reported run predates this provenance output. Its split composition, filters, and
source datasets are documented in the README and its test predictions are retained in
the repository; it should not be described as fully source/video-disjoint because the
downloaded MGB-3 records do not expose reliable video identifiers.
