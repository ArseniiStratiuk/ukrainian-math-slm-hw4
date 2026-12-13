# Ukrainian grade-5 math with a 4B LLM (UCU AI 2026, HW4)

Kaggle competition ukrainian-school-math-slm-hw4-ucu-ai-2026: a model with at most 4B parameters solves grade-5 math word problems in Ukrainian, scored by exact match of the final answer.

Report: https://arseniistratiuk.github.io/ukrainian-math-slm-hw4/

Result: final submission s9 scores 0.99438 public / 0.99478 private, s7 scores 0.99344 public / 0.99277 private. The best base prompt scores 0.90 on validation.

## Approach in four steps

1. Prompt the allowed base model (Gemma-3-4b-it) with step-by-step text or with a Python program that we run.
2. Fine-tune it with LoRA on its own correct solutions to the training problems (no outside data, no teacher model).
3. Let each fine-tuned model answer 5 times and take the most common answer.
4. Pool the answers of three fine-tuned versions (v3, v5, v6) and pick one per problem by vote (s7) or by a small gradient-boosting stacker (s9).

## Notebooks (executed, with outputs)

- notebooks/01_eda.ipynb: data size, skills in train and test, answer types, comma vs dot, example problems, validation split.
- notebooks/02_prompting.ipynb: prompt templates, base model results (zero-shot, few-shot, CoT, PoT), a live PoT example, per-skill method choice, error categories.
- notebooks/03_finetuning.ipynb: how the training data was built, data counts per version, LoRA settings, Kaggle log excerpt, training loss, validation results.
- notebooks/04_voting_and_ensemble.ipynb: greedy vs vote, pooled vote (reproduces s7 byte for byte), stacker (reproduces s9 byte for byte), table of all submissions.

## Folder layout

    notebooks/        the four notebooks above
    src/config.py     ROOT path (env HW4_ROOT, default = repo root)
    src/data/         validation split, prompt templates and prompt files
    src/inference/    generation with Unsloth, Python executor, answer extraction and scoring
    src/finetune/     building the training data (v1-v6) and LoRA training
    src/ensemble/     voting, pooled vote (s7), stacker (s9), answer store, submission writer
    src/analysis/     error sampling and categorisation
    src/kaggle/       Kaggle kernel builders and drivers (training and generation ran on Kaggle 2 x T4)
    data/             validation and train-part id lists (put Kaggle train.csv, test.csv here)
    runs/             validation ledger, compact answer store, training logs and data counts, submission table
    submissions/      the two final submission files (s7, s9)

## Models on Hugging Face

LoRA adapters for google/gemma-3-4b-it, each trained on all 1526 training problems:

- https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v5all (main model)
- https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v6all (rounding fix, voter in s7/s9)
- https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v3all (earlier version, voter in s7/s9)

## How to run

    pip install -r requirements.txt
    # download train.csv, test.csv, sample_submission.csv from Kaggle into data/
    python src/ensemble/pool_vote.py     # val score + submissions/s7_pool_v3v5v6.csv
    python src/ensemble/stack.py         # stacker CV + submissions/s9_stack_hgb.csv
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

The GPU steps (generation and LoRA training) ran as Kaggle kernels built by src/kaggle/make_sft_kernel.py, make_sft_v5_kernel.py and make_sft_v6_kernel.py; each driver lists the exact commands and settings.
