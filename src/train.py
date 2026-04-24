import os

import transformers.utils as _tu
if not hasattr(_tu, "TRANSFORMERS_CACHE"):
    _tu.TRANSFORMERS_CACHE = None

# Attention mask shape mismatch (singleton dimension bug)
def _patch_unsloth_attention():
    import pathlib, re

    cache_file = pathlib.Path(
        "/root/Gpt_oss/unsloth_compiled_cache/unsloth_compiled_module_gpt_oss.py"
    )
    if not cache_file.exists():
        return  # nothing to patch yet

    src = cache_file.read_text()
    target  = "attn_weights = attn_weights + attention_mask"
    guard   = "kv_len  = attn_weights.shape[-1]"

    if guard in src:
        print("[PATCH] Attention mask patch already applied.")
        return

    fix = (
        "seq_len = attn_weights.shape[-2]\n"
        "        kv_len  = attn_weights.shape[-1]\n"
        "        if attention_mask.shape[-1] != kv_len:\n"
        "            attention_mask = attention_mask[..., :kv_len]\n"
        "        if attention_mask.shape[-2] != seq_len:\n"
        "            attention_mask = attention_mask[..., -seq_len:, :]\n"
        "        attn_weights = attn_weights + attention_mask"
    )

    patched_src = src.replace(target, fix)
    cache_file.chmod(0o644)
    cache_file.write_text(patched_src)
    cache_file.chmod(0o444)  # lock again
    print("[PATCH] Attention mask shape patch applied and file locked.")

_patch_unsloth_attention()

os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["WANDB_DISABLED"] = "true"
os.environ["TRL_DISABLE_WEAVE"] = "1"

import sys
import unsloth
import json
from pathlib import Path

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState
from transformers import TrainingArguments

sys.path.append(str(Path(__file__).resolve().parent.parent))

from configs.train_config import (
    # paths
    TRAIN_PATH, VAL_PATH, CHECKPOINTS_DIR, FINAL_MODEL_DIR, LOGS_DIR,
    # model
    MODEL_NAME, LOAD_IN_4BIT, MAX_SEQ_LENGTH,
    # lora
    LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_BIAS, LORA_TARGET_MODULES,
    # grpo
    NUM_GENERATIONS, TEMPERATURE, MAX_PROMPT_LENGTH, MAX_COMPLETION_LENGTH,
    PER_DEVICE_TRAIN_BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE, WARMUP_STEPS, LR_SCHEDULER_TYPE, OPTIM,
    BETA, MAX_STEPS, SAVE_STEPS, LOGGING_STEPS,
    # early stopping
    EARLY_STOPPING_PATIENCE,
    # action types
    ALL_ACTION_TYPES,
)
from src.reward_functions import combined_reward, _extract_final_channel

# Harmony stop tokens
# <|return|> = 200002 : model signals it is done generating the final answer
# <|call|>   = 200012 : model signals a tool call (stop and handle it)
HARMONY_RETURN_TOKEN_ID = 200002
HARMONY_CALL_TOKEN_ID   = 200012

# Official recommended generation settings for gpt-oss
GENERATION_TEMPERATURE = 1.0
GENERATION_TOP_P       = 1.0
GENERATION_TOP_K       = 0

REASONING_PREFIX = "Reasoning: low\n\n"

# STEP 1 — Verify environment

def verify_environment():
    print("\n" + "="*60)
    print("ENVIRONMENT CHECK")
    print("="*60)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU detected. gpt-oss-20b QLoRA training requires a CUDA GPU "
            "with at least 15GB VRAM."
        )

    device_count = torch.cuda.device_count()
    for i in range(device_count):
        props   = torch.cuda.get_device_properties(i)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"  GPU {i}: {props.name}")
        print(f"    VRAM       : {vram_gb:.1f} GB")
        print(f"    CUDA Cap   : {props.major}.{props.minor}")
        print(f"    Multi-Proc : {props.multi_processor_count}")

    free, total = torch.cuda.mem_get_info(0)
    print(f"\n  Free VRAM  : {free  / (1024**3):.1f} GB")
    print(f"  Total VRAM : {total / (1024**3):.1f} GB")

    if (total / (1024**3)) < 14:
        raise RuntimeError(
            f"Insufficient VRAM: {total/(1024**3):.1f}GB detected. "
            f"Minimum 15GB required for gpt-oss-20b 4-bit + GRPO."
        )

    print(f"\n  PyTorch    : {torch.__version__}")
    print(f"  CUDA       : {torch.version.cuda}")
    print("="*60 + "\n")


# STEP 2 — Load model and tokenizer

def load_model_and_tokenizer():
    from unsloth import FastLanguageModel

    print("[LOAD] Loading gpt-oss-20b in 4-bit via Unsloth...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype          = None,
        load_in_4bit   = LOAD_IN_4BIT,
    )

    print(f"[OK] Model loaded: {MODEL_NAME}")
    print(f"     Parameters  : {model.num_parameters() / 1e9:.1f}B")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("[WARN] pad_token was None — set to eos_token.")

    tokenizer.padding_side    = "left"
    tokenizer.truncation_side = "left"

    print(f"[OK] padding_side     = left")
    print(f"[OK] pad_token        = {repr(tokenizer.pad_token)}")
    print(f"[OK] eos_token        = {repr(tokenizer.eos_token)}")
    print(f"[OK] model_max_length = {tokenizer.model_max_length}")

    try:
        return_tok = tokenizer.decode([HARMONY_RETURN_TOKEN_ID])
        call_tok   = tokenizer.decode([HARMONY_CALL_TOKEN_ID])
        print(f"[OK] <|return|> token id {HARMONY_RETURN_TOKEN_ID} → {repr(return_tok)}")
        print(f"[OK] <|call|>   token id {HARMONY_CALL_TOKEN_ID}   → {repr(call_tok)}")
    except Exception as e:
        print(f"[WARN] Could not verify Harmony token IDs: {e}")

    return model, tokenizer

# STEP 3 — Attach LoRA adapters

def attach_lora(model):
    from unsloth import FastLanguageModel

    print("\n[LORA] Attaching LoRA adapters...")

    model = FastLanguageModel.get_peft_model(
        model,
        r                          = LORA_R,
        lora_alpha                 = LORA_ALPHA,
        lora_dropout               = LORA_DROPOUT,
        bias                       = LORA_BIAS,
        target_modules             = LORA_TARGET_MODULES,
        use_gradient_checkpointing = "unsloth",
        random_state               = 42,
        use_rslora                 = False,
    )

    model.train()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    pct       = 100 * trainable / total

    print(f"[OK] LoRA attached")
    print(f"     Trainable params : {trainable:,} ({pct:.2f}% of total)")
    print(f"     Frozen params    : {total - trainable:,}")
    print(f"     Rank (r)         : {LORA_R}")
    print(f"     Alpha            : {LORA_ALPHA}")
    print(f"     Target modules   : {LORA_TARGET_MODULES}")

    return model

# STEP 4 — Load datasets

def _inject_reasoning_prefix(row):
    """
    Injects REASONING_PREFIX into the developer message content so the model
    suppresses long analysis chains and goes directly to the final channel.

    This is done as plain text inside the developer message — NOT via
    apply_chat_template(reasoning_effort='low') — because pre-rendering
    to a string causes GRPOTrainer to apply the template a second time,
    producing double-wrapped garbage tokens (жі.Mockito?).

    Keeps prompt as list-of-dicts so GRPOTrainer applies the template
    exactly once at training time.
    """
    prompt = row.get("prompt", [])
    if not isinstance(prompt, list) or len(prompt) == 0:
        return row

    new_prompt = []
    for msg in prompt:
        if msg.get("role") == "developer":
            content = msg.get("content", "")
            # Only inject if not already present (idempotent)
            if not content.startswith(REASONING_PREFIX):
                msg = {"role": "developer", "content": REASONING_PREFIX + content}
        new_prompt.append(msg)

    row["prompt"] = new_prompt
    return row


def _truncate_prompt_char_level(row, tokenizer, max_prompt_length: int) -> dict:
    """
    Truncates the user message so the total tokenised prompt length fits
    within max_prompt_length.

    CRITICAL: prompt stays as list-of-dicts throughout. apply_chat_template
    is called only temporarily to measure token length — the rendered string
    is NEVER stored back. GRPOTrainer handles final rendering at training time.
    """
    prompt = row.get("prompt", [])
    if not isinstance(prompt, list) or len(prompt) == 0:
        return row

    # Render temporarily just to count tokens — do NOT store this string.
    full_text = tokenizer.apply_chat_template(
        prompt,
        tokenize=False,
        add_generation_prompt=True,
    )
    total_ids = tokenizer.encode(full_text, add_special_tokens=True) 

    if len(total_ids) <= max_prompt_length:
        return row 

    # Find the last user message
    last_user_idx = None
    for i in range(len(prompt) - 1, -1, -1):
        if prompt[i].get("role") == "user":
            last_user_idx = i
            break

    if last_user_idx is None:
        return row

    user_content  = prompt[last_user_idx]["content"]
    overflow      = len(total_ids) - max_prompt_length
    chars_to_drop = int(overflow * 2.5)
    new_length    = max(200, len(user_content) - chars_to_drop)
    truncated     = user_content[:new_length]

    # Snap to last newline to avoid cutting mid-element-line
    last_nl = truncated.rfind("\n")
    if last_nl > new_length // 2:
        truncated = truncated[:last_nl]

    # Verification loop — re-encode to confirm it fits
    for _ in range(5):
        new_prompt = list(prompt)
        new_prompt[last_user_idx] = {"role": "user", "content": truncated}

        # Change this line in the verification loop:
        candidate_text = tokenizer.apply_chat_template(
            new_prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
        candidate_ids = tokenizer.encode(candidate_text, add_special_tokens=True) 


        if len(candidate_ids) <= max_prompt_length - 50:
            row["prompt"] = new_prompt  # store list-of-dicts, never the string
            return row

        truncated = truncated[:int(len(truncated) * 0.9)]
        last_nl   = truncated.rfind("\n")
        if last_nl > len(truncated) // 2:
            truncated = truncated[:last_nl]

    # Fallback — store whatever we have as list-of-dicts
    new_prompt = list(prompt)
    new_prompt[last_user_idx] = {"role": "user", "content": truncated}
    row["prompt"] = new_prompt
    return row


def load_datasets(tokenizer):
    from datasets import Dataset

    def load_jsonl(path: Path) -> Dataset:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return Dataset.from_list(rows)

    print("\n[DATA] Loading processed datasets...")
    train_dataset = load_jsonl(TRAIN_PATH)
    val_dataset   = load_jsonl(VAL_PATH)
    print(f"[OK] Train dataset : {len(train_dataset)} rows")
    print(f"[OK] Val dataset   : {len(val_dataset)} rows")
    print(f"     Columns       : {train_dataset.column_names}")

    # Step 1: inject reasoning prefix into developer message (plain text, no rendering)
    print("[DATA] Injecting reasoning_effort=low prefix into developer messages...")
    train_dataset = train_dataset.map(_inject_reasoning_prefix)
    val_dataset   = val_dataset.map(_inject_reasoning_prefix)

    # Step 2: truncate long prompts (keeps list-of-dicts format)
    print("[DATA] Truncating long prompts (character-level, preserving HTML structure)...")
    train_dataset = train_dataset.map(
        lambda row: _truncate_prompt_char_level(row, tokenizer, MAX_PROMPT_LENGTH)
    )
    val_dataset = val_dataset.map(
        lambda row: _truncate_prompt_char_level(row, tokenizer, MAX_PROMPT_LENGTH)
    )

    # Step 3: confirm prompts are still list-of-dicts (NOT pre-rendered strings)
    sample = train_dataset[0]
    prompt_type = type(sample["prompt"]).__name__
    is_list     = isinstance(sample["prompt"], list)
    has_prefix  = (
        is_list and
        any(
            msg.get("role") == "developer" and
            REASONING_PREFIX in msg.get("content", "")
            for msg in sample["prompt"]
        )
    )
    print(f"[OK] prompt column type : {prompt_type} ({'list-of-dicts ✓' if is_list else 'STRING — BAD'})")
    print(f"[OK] reasoning prefix injected : {has_prefix}")

    # Step 4: length check
    sample_lengths = []
    for row in list(train_dataset)[:50]:
        text = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True,
        )
        sample_lengths.append(len(tokenizer.encode(text)))
    if sample_lengths:
        over = sum(1 for l in sample_lengths if l > MAX_PROMPT_LENGTH)
        print(f"[DATA] Prompt length check (first 50 train rows):")
        print(f"       max={max(sample_lengths)}, mean={sum(sample_lengths)//len(sample_lengths)}")
        print(f"       over_limit={over}/50 (should be 0)")

    # Step 5: diagnostic — show tail of rendered prompt to confirm readable HTML
    sample_text = tokenizer.apply_chat_template(
        train_dataset[0]["prompt"], tokenize=False, add_generation_prompt=True,
    )
    print("\n[DIAG] Last 400 chars of rendered prompt[0]:")
    print("-" * 60)
    print(sample_text[-400:])
    print("-" * 60)

    return train_dataset, val_dataset

# STEP 5 — Validation callback

class ValidationCallback(TrainerCallback):
    def __init__(self, model, tokenizer, val_dataset):
        self.model          = model
        self.tokenizer      = tokenizer
        self.val_dataset    = val_dataset
        self.best_accuracy  = 0.0
        self.patience_count = 0
        self.history        = []
        self.log_path       = LOGS_DIR / "val_log.jsonl"
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

    def on_save(
        self,
        args:    TrainingArguments,
        state:   TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        self._evaluate(state.global_step)
        if self.patience_count >= EARLY_STOPPING_PATIENCE:
            print(f"\n[EARLY STOP] No improvement for {EARLY_STOPPING_PATIENCE} checkpoints.")
            print(f"[EARLY STOP] Best val accuracy : {self.best_accuracy:.4f}")
            print(f"[EARLY STOP] Stopping at step  : {state.global_step}")
            control.should_training_stop = True
        return control

    def _evaluate(self, step: int) -> dict:
        print(f"\n[VAL] Running validation at step {step}...")
        self.model.eval()

        correct_type = 0
        exact_match  = 0
        total        = 0

        for row in self.val_dataset:
            try:
                prompt = row["prompt"]
                # prompt is list-of-dicts — render normally, no reasoning_effort kwarg
                prompt_text = self.tokenizer.apply_chat_template(
                    prompt,
                    tokenize=False,
                    add_generation_prompt=True,
                )

                inputs = self.tokenizer(
                    prompt_text,
                    return_tensors = "pt",
                    truncation     = True,
                    max_length     = MAX_PROMPT_LENGTH,
                ).to("cuda")

                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens = MAX_COMPLETION_LENGTH,
                        do_sample      = False,
                        temperature    = None,
                        pad_token_id   = self.tokenizer.pad_token_id,
                        eos_token_id   = [HARMONY_RETURN_TOKEN_ID, HARMONY_CALL_TOKEN_ID],
                    )

                # Keep special tokens so _extract_final_channel can parse Harmony format
                generated = self.tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=False,
                ).strip()

                generated_json = _extract_final_channel(generated) or generated

                try:
                    pred_parsed = json.loads(generated_json)
                    pred_action = pred_parsed["action"][0]
                    pred_type   = [k for k, v in pred_action.items() if v is not None]
                    pred_type   = pred_type[0] if pred_type else None
                except Exception:
                    pred_type = None

                try:
                    gt_parsed = json.loads(row["ground_truth"])
                    gt_action = gt_parsed["action"][0]
                    gt_type   = [k for k, v in gt_action.items() if v is not None]
                    gt_type   = gt_type[0] if gt_type else None
                except Exception:
                    gt_type = None

                if pred_type and gt_type and pred_type == gt_type:
                    correct_type += 1
                if generated_json.strip() == row["ground_truth"].strip():
                    exact_match += 1
                total += 1

            except Exception as e:
                print(f"[WARN] Val inference failed on one row: {e}")
                total += 1

        self.model.train()

        metrics = {
            "step":                step,
            "val_action_type_acc": round(correct_type / max(total, 1), 4),
            "val_exact_match":     round(exact_match  / max(total, 1), 4),
            "val_total_rows":      total,
        }

        print(f"[VAL] Step {step:>4} | "
              f"ActionTypeAcc={metrics['val_action_type_acc']:.3f} | "
              f"ExactMatch={metrics['val_exact_match']:.3f}")

        with open(self.log_path, "a") as f:
            f.write(json.dumps(metrics) + "\n")

        current_acc = metrics["val_action_type_acc"]
        if current_acc > self.best_accuracy:
            self.best_accuracy  = current_acc
            self.patience_count = 0
            print(f"[VAL] New best accuracy: {self.best_accuracy:.4f}")
        else:
            self.patience_count += 1
            print(f"[VAL] No improvement. "
                  f"Patience: {self.patience_count}/{EARLY_STOPPING_PATIENCE}")

        self.history.append(metrics)
        return metrics


# STEP 6 — Build GRPO config

def build_grpo_config(tokenizer):
    from trl import GRPOConfig

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    config = GRPOConfig(
        # generation
        num_generations       = NUM_GENERATIONS,
        temperature           = GENERATION_TEMPERATURE,
        max_prompt_length     = MAX_PROMPT_LENGTH,
        max_completion_length = MAX_COMPLETION_LENGTH,

        generation_kwargs = {
            "max_new_tokens": MAX_COMPLETION_LENGTH,
            "do_sample":      True,
            "temperature":    GENERATION_TEMPERATURE,
            "top_p":          GENERATION_TOP_P,
            "top_k":          GENERATION_TOP_K,
            "pad_token_id":   tokenizer.pad_token_id,
            "eos_token_id":   [HARMONY_RETURN_TOKEN_ID, HARMONY_CALL_TOKEN_ID],
        },

        # precision
        bf16 = True,

        # batch and gradient
        per_device_train_batch_size = PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps = GRADIENT_ACCUMULATION_STEPS,
        max_grad_norm               = 1.0,

        # learning rate
        learning_rate     = LEARNING_RATE,
        warmup_steps      = WARMUP_STEPS,
        lr_scheduler_type = LR_SCHEDULER_TYPE,
        optim             = OPTIM,

        beta = BETA,

        # training duration
        max_steps = MAX_STEPS,

        # logging and saving
        logging_steps = LOGGING_STEPS,
        save_steps    = SAVE_STEPS,
        output_dir    = str(CHECKPOINTS_DIR),

        # misc
        remove_unused_columns = False,
        report_to             = "none",
        use_vllm              = False,
        seed                  = 42,
    )

    return config


# STEP 7 — Save final model

def save_model(model, tokenizer):
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    adapter_path = FINAL_MODEL_DIR / "lora_adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"[SAVED] LoRA adapter → {adapter_path}")


# MAIN

def main():
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.suppress_errors  = True

    # 1. Environment check
    verify_environment()

    # 2. Load model + tokenizer
    model, tokenizer = load_model_and_tokenizer()

    # 3. Attach LoRA
    model = attach_lora(model)

    # 4. Load datasets
    train_dataset, val_dataset = load_datasets(tokenizer)

    # 5. Build GRPO config
    grpo_config = build_grpo_config(tokenizer)

    # 6. Build validation callback
    val_callback = ValidationCallback(model, tokenizer, val_dataset)

    # 7. Build trainer
    from trl import GRPOTrainer

    print("\n[TRAIN] Initializing GRPOTrainer...")

    trainer = GRPOTrainer(
        model         = model,
        tokenizer     = tokenizer,
        reward_funcs  = [combined_reward],
        args          = grpo_config,
        train_dataset = train_dataset,
        callbacks     = [val_callback],
    )

    print("[OK] GRPOTrainer initialized")
    print(f"     Steps             : {MAX_STEPS}")
    print(f"     Generations       : {NUM_GENERATIONS}")
    print(f"     Effective batch   : {PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"     Max completion    : {MAX_COMPLETION_LENGTH} tokens")
    print(f"     Max prompt        : {MAX_PROMPT_LENGTH} tokens")
    print(f"     Temperature       : {GENERATION_TEMPERATURE}")
    print(f"     Top-p             : {GENERATION_TOP_P}")
    print(f"     Top-k             : {GENERATION_TOP_K}")
    print(f"     KL beta           : {BETA}")
    print(f"     Max grad norm     : 1.0")
    print(f"     Reasoning mode    : low (injected via developer message)")
    print(f"     Stop tokens       : <|return|>={HARMONY_RETURN_TOKEN_ID}, <|call|>={HARMONY_CALL_TOKEN_ID}")
    print(f"     Checkpoints       : every {SAVE_STEPS} steps → {CHECKPOINTS_DIR}")

    # 8. Resume from checkpoint if available
    last_checkpoint = None
    if CHECKPOINTS_DIR.exists():
        checkpoints = sorted(CHECKPOINTS_DIR.glob("checkpoint-*"))
        if checkpoints:
            last_checkpoint = str(checkpoints[-1])
            print(f"\n[RESUME] Resuming from checkpoint: {last_checkpoint}")

    # 9. Train
    print("\n[TRAIN] Starting GRPO training...\n")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    # 10. Save
    print("\n[SAVE] Saving final model...")
    save_model(model, tokenizer)

    # 11. Summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"  Best val acc    : {val_callback.best_accuracy:.4f}")
    print(f"  Final model     : {FINAL_MODEL_DIR}")
    print(f"  Val log         : {LOGS_DIR / 'val_log.jsonl'}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
