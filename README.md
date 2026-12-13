# Ukrainian grade-5 math with a 4B LLM (UCU AI 2026, HW4)

Kaggle competition: ukrainian-school-math-slm-hw4-ucu-ai-2026. A model of at most 4B parameters solves grade-5 math word problems in Ukrainian. Metric: exact-match accuracy of the final answer in a canonical format.

Report: https://arseniistratiuk.github.io/ukrainian-math-slm-hw4/ (source: report.md)

Models (LoRA adapters on google/gemma-3-4b-it, public on Hugging Face):
- https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v5all (main model)
- https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v3all (earlier version)

The v6 adapters are not published. v6 is only one of the voters in the final pooled submissions.

## Idea in short

The only allowed models are Gemma-3-4b-it, MamayLM-Gemma-3-4B-IT and fine-tunes of them, and no outside data or teacher model is used. The training data are the model's own solutions to the competition training questions, kept only when the answer matches the gold answer of train.csv (rejection sampling). For each skill the solution is either Python code that we execute (program of thought, PoT) or step-by-step text (CoT), chosen by which worked better on the training part. Skills the model could not solve are filled with hint-guided and then gold-guided generation (the hints and gold answers are used only to generate training data, never in the inference prompt). At inference the model answers greedily and with 4 samples, and the most common answer wins. The final submissions pool the answers of three models (v3, v5, v6).

## Data split

train.csv (1526 rows) is split into a training part (1068 rows) and a validation part (458 rows), stratified by skill, seed in data/split_meta.json. Models for validation are trained on the training part only. Models for the test set are trained on all 1526 rows. Only the id lists are in this repo (data/val_ids.csv, data/trainpart_ids.csv). The competition files themselves (train.csv, test.csv, sample_submission.csv) are not included: download them from Kaggle into data/.

## Order to run

1. src/make_split.py: makes the ids split.
2. src/prompts.py: prompt templates (PoT, CoT, mix); builds the prompt files from the competition csv files.
3. src/gen_unsloth.py: greedy generation with Unsloth (fp16 on a T4). src/gen_unsloth_sc.py: the same with sampling (n samples, temperature 0.7) and partial saves.
4. src/pot_exec.py: runs the Python code the model wrote and extracts its answer. src/score.py: answer extraction, canonicalisation (canon) and scoring, appends to runs/LEDGER.csv.
5. src/build_sft.py, src/build_mix.py (v3 version: src/build_mix_v3.py): build the SFT file from correct self-generated samples. v5 adds src/make_rat_prompts.py (gold-guided generation for rows that are still unsolved). v6 adds src/make_v6_prompts.py, src/make_mix_v6.py and src/round_general.py (replaces rounding targets by verified programs). src/check_targets.py checks CoT targets for false steps.
6. src/sft_unsloth.py: LoRA SFT (r 16, 2 epochs, lr 2e-4, batch 4x4, fp16, seed 3407).
7. The runs were done on Kaggle (2x T4). The kernel makers and drivers are src/make_sft_kernel.py + src/kaggle_sft_driver.py (v3), src/kaggle_sc_driver.py (v4 sampling), src/make_sft_v5_kernel.py + src/kaggle_sft_v5_driver.py (v5), src/kaggle_sc_wide_driver.py and src/kaggle_sc_widetest_driver.py (sampling on all skills), src/make_sft_v6_kernel.py + src/kaggle_sft_v6_driver.py (v6).
8. src/vote.py: majority vote over greedy answer + samples (ties go to greedy). src/pool_vote.py: pooled vote over v3, v5 and v6 (submission s7). src/stack.py: gradient boosting over the pooled candidates, 5-fold cross-validated on the validation rows (submission s9, built with FORCE=1 although its cross-validated score of 450/458 did not reach the 453 gate set beforehand). src/pool_base.py adds the untrained base model as extra voters (s8, not selected). src/make_submission.py, src/route_submit.py: build submission csv files.
9. Analysis helpers: src/categorise.py, src/dump_errors.py, src/combine.py, eda/eda.py.

## Results

All scores are in runs/LEDGER.csv (validation accuracy per run) and in the Kaggle public leaderboard. Final submissions chosen on Kaggle: submissions/s9_stack_hgb.csv (public 0.99438) and submissions/s7_pool_v3v5v6.csv (public 0.99344). Public score is computed on 30 percent of the test rows.

## Notes

- Scripts keep absolute paths /workspace/hw4/... (data, runs, prompts, outputs). Put the repo or a symlink there to run them unchanged.
- Package versions seen on Kaggle are in requirements.txt (unsloth 2026.12.6, transformers 5.18.0, torch 2.11.0). Gemma 3 is unstable in fp16 outside Unsloth, and bfloat16 is not available on a T4.
- Not included: model weights (see the Hugging Face links), generated outputs, SFT data and prompt files (they contain competition questions), Kaggle kernel bundles, cluster and Colab helper scripts.
