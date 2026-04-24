# src/evaluate.py
# ─────────────────────────────────────────────────────────────────────────────
# Evaluates trained model on test set with strict metrics.
# ─────────────────────────────────────────────────────────────────────────────

import json
import sys
from pathlib import Path
from collections import defaultdict

import torch
from datasets import load_dataset

sys.path.append(str(Path(__file__).resolve().parent.parent))

from configs.train_config import *
from src.reward_functions import (
    extract_action_type_from_parsed,
    extract_index_from_parsed,
    extract_text_from_parsed,
)

from unsloth import FastLanguageModel


# STEP 1 — Load Model

def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(FINAL_MODEL_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
        dtype=torch.bfloat16,
    )

    model.eval()
    print("[MODEL] Loaded trained model")

    return model, tokenizer

# STEP 2 — Load Test Dataset

def load_test_data():
    dataset = load_dataset(
        "json",
        data_files=str(TEST_PATH),
        split="train"
    )

    print(f"[DATA] Test size: {len(dataset)}")
    return dataset


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Generate Prediction
# ─────────────────────────────────────────────────────────────────────────────

def generate(model, tokenizer, prompt):
    """
    Generate a single deterministic output (greedy decoding).
    """

    inputs = tokenizer.apply_chat_template(
        prompt,
        tokenize=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=MAX_COMPLETION_LENGTH,
            do_sample=False,  # greedy
            temperature=0.0,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only assistant part (after last assistant role)
    if "assistant" in decoded:
        decoded = decoded.split("assistant")[-1].strip()

    return decoded


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Evaluation Metrics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, tokenizer, dataset):
    total = len(dataset)

    action_correct = 0
    index_correct = 0
    exact_match = 0

    per_action_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    failures = []

    for i, row in enumerate(dataset):
        prompt = row["prompt"]
        gt_str = row["ground_truth"]

        pred_str = generate(model, tokenizer, prompt)

        # parse predictions
        try:
            pred = json.loads(pred_str)
            gt   = json.loads(gt_str)
        except:
            failures.append((i, "parse_error", pred_str))
            continue

        pred_type = extract_action_type_from_parsed(pred)
        gt_type   = extract_action_type_from_parsed(gt)

        per_action_stats[gt_type]["total"] += 1

        # ── Action Type Accuracy ───────────────────────────────
        if pred_type == gt_type:
            action_correct += 1
            per_action_stats[gt_type]["correct"] += 1

        # ── Index Accuracy ────────────────────────────────────
        pred_idx = extract_index_from_parsed(pred)
        gt_idx   = extract_index_from_parsed(gt)

        if gt_idx is not None and pred_idx == gt_idx:
            index_correct += 1

        # ── Exact Match ───────────────────────────────────────
        if pred == gt:
            exact_match += 1

        else:
            failures.append((i, "mismatch", pred_str))

        # progress
        if (i + 1) % 10 == 0:
            print(f"[PROGRESS] {i+1}/{total}")

    # Final Metrics

    action_acc = action_correct / total
    index_acc  = index_correct / total
    exact_acc  = exact_match / total

    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)

    print(f"\nTotal samples: {total}")

    print(f"\nAction Type Accuracy : {action_acc:.4f}")
    print(f"Index Accuracy       : {index_acc:.4f}")
    print(f"Exact Match Accuracy : {exact_acc:.4f}")

    print("\nPer Action Type Accuracy:")
    for action, stats in per_action_stats.items():
        acc = stats["correct"] / stats["total"]
        print(f"  {action:<30} {acc:.4f} ({stats['correct']}/{stats['total']})")

    print("\nFailures (first 10):")
    for f in failures[:10]:
        print(f)

    print("="*60)

    return {
        "action_acc": action_acc,
        "index_acc": index_acc,
        "exact_acc": exact_acc,
        "failures": failures,
    }

# MAIN

def main():
    model, tokenizer = load_model()
    dataset = load_test_data()

    evaluate(model, tokenizer, dataset)


if __name__ == "__main__":
    main()