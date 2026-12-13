---
title: "Homework 4 -- Solving Ukrainian School Math with a Small Language Model"
author: Arsenii Stratiuk
course: Artificial Intelligence, UCU
date: 2026-12-13
---

## Task, rules and validation

The task is to answer 3561 Ukrainian 5th-grade math problems, each with a single number as the answer. The organisers gave 1526 training problems with answers, each tagged with one of 29 skills, such as rounding or reducing fractions. The metric is accuracy after both answers are written in one canonical format: decimals with a dot and no trailing zeros, fractions as a/b in lowest terms. The public leaderboard uses 30% of the test and the private one the other 70%. Only gemma-3-4b-it and MamayLM-Gemma-3-4B-IT-v1.0, or fine-tunes of them, may produce answers. I used no teacher model and no external data.

I split the training data 70/30, stratified by skill with a fixed seed: 1068 problems for training and 458 for validation. I did not tune hyperparameters; LoRA rank 16, 2 epochs and learning rate 2e-4 stayed fixed. I compared recipes instead: the prompt, the training data and the voting rule. For each recipe I trained a twin model on the 1068 problems and scored it on the 458 it had never seen. When a recipe won, I retrained it with the same settings on all 1526 problems for the test, and the twin's score is my estimate of its quality. I used one split instead of cross-validation because one fine-tuning run took about 2.4 hours on Kaggle's two T4 GPUs.

To avoid data leakage, the twins never saw validation problems, the organisers' hints were used only to generate training data and never at inference, and I never trained on my own test predictions. The one choice made on validation itself was the per-skill routing of submission s2, and its validation score (95.0%) was accordingly higher than its public score (92.0%).

## Prompting and tool use

I compared prompts on the untrained models. Zero-shot asks for the answer only and gave 65.7% for Gemma and 69.7% for MamayLM. Few-shot adds three solved examples of the same skill and gave 79.7% for Gemma. Chain of thought, the organisers' prompt that asks for steps and a final line "Vidpovid: <number>", gave 83.2%.

The answer format is handled in three layers. The prompt states the format rules, a regular expression takes the number after the last "Vidpovid:", and a small deterministic function writes it in canonical form, reducing fractions with Python's fractions module. The same function is used for validation and every submission. With it, Gemma's chain of thought rises from 83.2% to 90.0%, so many of its errors were correct answers in the wrong format. I did not use constrained decoding, because the reasoning is free text and the fine-tuned model almost never broke the format.

In program of thought the model writes a short Python program that stores the result in a variable called answer, and my code runs it. This is tool use: the model decides what to compute and Python does the arithmetic exactly. Gemma reached 88.2% with it. The two methods fail on different problems: chain-of-thought errors were mostly arithmetic slips (22 of 49), while Python fails when the model misreads the question. So I routed by skill, using chain of thought for 8 skills and Python for the other 21. This submission (s2) scored 92.0% on the public leaderboard against 84.4% for Python alone.

## Self-consistency

Self-consistency asks the same question several times with sampling and takes the most common answer. It needs a temperature above zero, because at zero the model always picks its most likely token and every attempt is identical. Temperature divides the token scores before they become probabilities; below one the top token becomes more likely, above one the choice becomes more random. I sampled at T = 0.7.

The rule was fixed in advance: the greedy answer plus 4 samples, plurality vote, ties go to greedy. Voting on the 6 weakest skills moved the v3 model from 441 to 445 of 458, mostly by fixing arithmetic slips in division with remainder. With voting on all skills, the v5 model went from 442 to 450. A single sample was right less often than greedy (86.7% against 89.5% on the weak skills), yet the vote of five beat greedy, because the samples make different mistakes that rarely agree. Voting fixes random errors, not systematic ones: in fraction reducing the model misread the question the same way in all 5 attempts.

## Fine-tuning

I had no teacher model, so Gemma generated its own training data. For every training problem Gemma wrote solutions as Python and as step-by-step text, and I kept only those whose final answer matched the gold answer exactly. For each skill I kept the method that solved it more often, so the fine-tuned model learned to choose between code and text itself. I fine-tuned gemma-3-4b-it on these solutions with LoRA: rank 16, alpha 16, 2 epochs, learning rate 2e-4, effective batch 16, maximum length 1024 tokens. LoRA freezes each large weight matrix $W$ and learns a low-rank update, so the layer uses $W + BA$, where $B$ and $A$ are thin matrices of rank 16. Only $A$ and $B$ are trained, well under 1% of the parameters, so a 4B model fits on a T4.

The data went through four versions, each scored by its twin with greedy decoding. v1 had 1013 examples, missed 55 problems Gemma could not solve, and scored 437, against 412 for the best prompt. v3 added the organisers' hints to the generation prompt, cut the unsolved problems to 26, and scored 441. v5 added rationalization: for problems still unsolved, Gemma received the gold answer and explained how to reach it, and I rejected explanations that use the given answer directly. Only 2 problems stayed unsolved, the full set had 1556 examples, and the twin scored 442, or 450 with voting. v6 kept only rounding programs that also round 15 other numbers correctly, because some v5 rounding solutions reached the right answer with wrong steps. Rounding errors fell from 3 to 0, but v6 scored 449 with voting, so v5 stayed the main model. Overall, fine-tuning raised validation accuracy from 90.0% to 96.5% greedy and 98.3% with voting. The adapters are public on Hugging Face ([v5](https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v5all), [v3](https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v3all), [v6](https://huggingface.co/arsenii-stratiuk/hw4-gemma3-4b-math-uk-lora-v6all)).

## Final pipeline and results

The final pipeline runs v3, v5 and v6 on every test problem, each giving one greedy answer and 4 samples. Submission s7 takes a plurality vote over all 15 answers. The models were trained on different data and make different mistakes, so the pooled vote scored 451 of 458 on validation. Submission s9 replaces the plain vote with a small gradient-boosting classifier that scores each candidate answer from its votes per model, greedy agreement, skill and answer type, and picks the best one. It was trained on the validation problems with 5-fold cross-validation, scored 450 out-of-fold, and changed 8 test answers relative to s7. I selected s9 and s7 as final submissions. On the private leaderboard s9 scored 0.99478 and s7 scored 0.99277, against 0.83634 for my first submission with base Gemma and Python.

## What worked and what did not

Three ideas gave the largest gains: one canonical answer format, fine-tuning Gemma on its own verified solutions with rationalization for the hard problems, and voting across several differently trained models. Few-shot prompting lost to step-by-step reasoning, extra answer-cleaning rules changed no score, and v6 alone was slightly worse than v5. Adding base Gemma answers to the pool (s8) lowered the public score to 0.99250, so I dropped it, although its private score of 0.99358 was higher than s7. The remaining errors are mostly systematic misreadings, which only better training data for those skills would fix.

Code, notebooks and all run artifacts are in this repository; see the [README](https://github.com/ArseniiStratiuk/ukrainian-math-slm-hw4#readme).
