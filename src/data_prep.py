#data_prep

import sys
sys.stdout.reconfigure(encoding='utf-8')

import ast
import re
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.append(str(Path(__file__).resolve().parent.parent))
from configs.train_config import (
    RAW_DATASET_PATH,
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    DATA_PROCESSED_DIR,
    OVERSAMPLE_CONFIG,
    ALL_ACTION_TYPES,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    RANDOM_SEED,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# STEP 1 — Load raw JSONL

def load_raw(path: Path) -> list[dict]:
    rows, errors = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append((line_no, str(e)))

    if errors:
        print(f"[WARN] {len(errors)} lines failed to parse:")
        for line_no, err in errors:
            print(f"  Line {line_no}: {err}")

    print(f"[OK] Loaded {len(rows)} rows from {path}")
    return rows


# STEP 2 — Extract action type

def extract_action_type(row: dict) -> str | None:
    try:
        assistant_content = row["messages"][2]["content"]
        if isinstance(assistant_content, str):
            assistant_content = json.loads(assistant_content)
        action_dict = assistant_content["action"][0]
        non_null_keys = [k for k, v in action_dict.items() if v is not None]
        if len(non_null_keys) != 1:
            return None
        return non_null_keys[0]
    except Exception:
        return None


# STEP 3 — HTML cleaning

def clean_html_field(html_raw) -> str:

    # 1. Resolve to Python object if still a string
    if isinstance(html_raw, str):
        try:
            html_raw = json.loads(html_raw)
        except (json.JSONDecodeError, ValueError):
            pass

    if isinstance(html_raw, str):
        try:
            html_raw = ast.literal_eval(html_raw)
        except (ValueError, SyntaxError):
            pass

    # If still a string (ast failed on truncated list-repr)
    if isinstance(html_raw, str):
        text_match = re.search(
            r"\{['\"]type['\"]\s*:\s*['\"]text['\"]\s*,\s*['\"]text['\"]\s*:\s*['\"]?(.*)",
            html_raw,
            re.DOTALL,
        )
        if text_match:
            html_raw = text_match.group(1)
            for cutoff in ["\"}, {", "'}, {", "\"}, [", "'}, ["]:
                idx = html_raw.find(cutoff)
                if idx != -1:
                    html_raw = html_raw[:idx]
                    break

    # 2. Extract text blocks from list, discard image_url blocks
    if isinstance(html_raw, list):
        text_parts = []
        for item in html_raw:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text = item.get("text", "")
                    if isinstance(text, str) and text.strip():
                        text_parts.append(text)
            elif isinstance(item, str):
                text_parts.append(item)
        html_str = "\n".join(text_parts)
    elif isinstance(html_raw, str):
        html_str = html_raw
    else:
        html_str = str(html_raw)
    
    # Unescape BEFORE marker search 

    html_str = html_str.replace("\\n", "\n").replace("\\t", "\t")

    # ── 4. Truncate at image_url leak boundary ────────────────────────────────
    IMAGE_LEAK_MARKERS = [
        "', 'image_url'",
        "'type': 'image_url'",
        "\"type\": \"image_url\"",
        "image_url",
    ]
    for marker in IMAGE_LEAK_MARKERS:
        idx = html_str.find(marker)
        if idx != -1:
            html_str = html_str[:idx]
            break

    # ── 5. Strip session-header boilerplate before [Start of page] ───────────
    markers = ["[Start of page]", "Interactive elements from top layer", "[0]<"]
    for marker in markers:
        idx = html_str.find(marker)
        if idx != -1:
            html_str = html_str[idx:]
            break

    # ── 6. Remove known noise tokens ─────────────────────────────────────────
    for noise in ["### OUTPUT ###", "Output:", "\r"]:
        html_str = html_str.replace(noise, "")

    return html_str.strip()

# STEP 4 — Process a single row

# The developer message is the "system prompt" in Harmony terminology.
# It contains task instructions. The example shows the correct output format:
# <|channel|>final<|message|>{...}<|return|>
# When skip_special_tokens=True this appears as 'final\n{...}'.
DEVELOPER_INSTRUCTION = (
    "You are a browser automation agent.\n\n"
    "Output ONLY valid JSON in the `final` channel. "
    "Skip analysis and commentary. Go directly to final.\n\n"
    "Schema — exactly one key non-null, all others null:\n"
    '{"action":[{"click_element_by_index":null,"input_text":null,'
    '"select_dropdown_option":null,"full_page_scroll_down":null,'
    '"full_page_scroll_up":null,"quarter_page_scroll_down":null,'
    '"quarter_page_scroll_up":null,"hover_direct":null,"switch_tab":null,'
    '"wait":null,"go_to_url":null,"go_back":null,"done":null,'
    '"close_tab":null,"open_tab":null,"send_keys":null,'
    '"extract_content":null,"get_ax_tree":null,"get_dropdown_options":null,'
    '"upload_file":null,"third_party_authentication_wait":null,'
    '"close_overlay":null}]}\n\n'
    "Example:\n"
    "Task: Click login button\nHTML: [5]<button>Login</button>\n"
    "final\n"   # The 'final' channel marker on its own line, then JSON body
    '{"action":[{"click_element_by_index":{"index":5,"xpath":null},'
    '"input_text":null,"select_dropdown_option":null,'
    '"full_page_scroll_down":null,"full_page_scroll_up":null,'
    '"quarter_page_scroll_down":null,"quarter_page_scroll_up":null,'
    '"hover_direct":null,"switch_tab":null,"wait":null,"go_to_url":null,'
    '"go_back":null,"done":null,"close_tab":null,"open_tab":null,'
    '"send_keys":null,"extract_content":null,"get_ax_tree":null,'
    '"get_dropdown_options":null,"upload_file":null,'
    '"third_party_authentication_wait":null,"close_overlay":null}]}'
)

MAX_HTML_CHARS          = 1500
MAX_CURRENT_STATE_CHARS = 800


def process_row(row: dict) -> dict | None:
    try:
        messages = row["messages"]
        user_msg = messages[1]
        asst_msg = messages[2]

        # ── User content ──────────────────────────────────────────────────────
        user_content = user_msg["content"]
        if isinstance(user_content, str):
            try:
                user_content = json.loads(user_content)
            except Exception:
                return None
        if not isinstance(user_content, dict):
            return None

        task_str      = str(user_content.get("task", "")).strip()
        html_raw      = user_content.get("html", "")
        current_state = user_content.get("current_state", "")

        if isinstance(current_state, dict):
            parts = []
            for key in ("next_goal", "memory", "evaluation_previous_goal"):
                val = current_state.get(key, "")
                if val:
                    parts.append(f"{key}: {val}")
            current_state = "\n".join(parts)
        current_state = str(current_state).strip()

        # ── Clean HTML ────────────────────────────────────────────────────────
        html_str = clean_html_field(html_raw)

        if len(html_str) > MAX_HTML_CHARS:
            html_str = html_str[:MAX_HTML_CHARS]
        if len(current_state) > MAX_CURRENT_STATE_CHARS:
            current_state = current_state[:MAX_CURRENT_STATE_CHARS]

        # ── Build user message ────────────────────────────────────────────────
        user_content_clean = (
            f"Task:\n{task_str}\n\n"
            f"Current State:\n{current_state}\n\n"
            f"HTML:\n{html_str}"
        )

        # ── Assistant / ground truth ──────────────────────────────────────────
        asst_content = asst_msg["content"]
        if isinstance(asst_content, dict):
            ground_truth_str = json.dumps(asst_content, ensure_ascii=False)
        elif isinstance(asst_content, str):
            json.loads(asst_content)   # validate — raises if invalid
            ground_truth_str = asst_content
        else:
            return None

        # ── Action type ───────────────────────────────────────────────────────
        action_type = extract_action_type(row)
        if action_type is None:
            return None

        return {
            "prompt": [
                {"role": "developer", "content": DEVELOPER_INSTRUCTION},
                {"role": "user",      "content": user_content_clean},
            ],
            "ground_truth": ground_truth_str,
            "task":         task_str,
            "html":         html_str,
            "action_type":  action_type,
        }

    except Exception:
        return None

# STEP 5 — Stratified split

def stratified_split(
    rows: list[dict],
    labels: list[str],
) -> tuple[list[dict], list[dict], list[dict]]:
    indices = np.arange(len(rows))

    splitter_test = StratifiedShuffleSplit(
        n_splits=1, test_size=TEST_RATIO, random_state=RANDOM_SEED,
    )
    trainval_idx, test_idx = next(splitter_test.split(indices, labels))

    val_ratio_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    trainval_labels    = [labels[i] for i in trainval_idx]

    splitter_val = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio_adjusted, random_state=RANDOM_SEED,
    )
    rel_train_idx, rel_val_idx = next(
        splitter_val.split(trainval_idx, trainval_labels)
    )

    train_idx = trainval_idx[rel_train_idx]
    val_idx   = trainval_idx[rel_val_idx]

    return (
        [rows[i] for i in train_idx],
        [rows[i] for i in val_idx],
        [rows[i] for i in test_idx],
    )


# STEP 6 — Oversample minorities in train only

def oversample_train(train_rows: list[dict]) -> list[dict]:
    oversampled = list(train_rows)
    for action_type, multiplier in OVERSAMPLE_CONFIG.items():
        minority_rows = [r for r in train_rows if r["action_type"] == action_type]
        if not minority_rows:
            print(f"[WARN] No rows for action_type='{action_type}' in train")
            continue
        oversampled.extend(minority_rows * (multiplier - 1))
        print(f"[OVERSAMPLE] {action_type}: "
              f"{len(minority_rows)} → {len(minority_rows) * multiplier} rows")
    random.shuffle(oversampled)
    return oversampled


# STEP 7 — Validation

def validate_splits(
    train_rows: list[dict],
    val_rows:   list[dict],
    test_rows:  list[dict],
    original_rows: list[dict],
) -> bool:
    print("\n" + "="*60)
    print("VALIDATION REPORT")
    print("="*60)

    all_passed = True

    # ── Check 1: Row counts ───────────────────────────────────────────────────
    print(f"\n[1] Row Counts")
    print(f"    Train : {len(train_rows)}")
    print(f"    Val   : {len(val_rows)}")
    print(f"    Test  : {len(test_rows)}")

    # ── Check 2: Action type distribution ────────────────────────────────────
    print(f"\n[2] Action Type Distribution")
    for split_name, split_rows in [("Train", train_rows),
                                    ("Val",   val_rows),
                                    ("Test",  test_rows)]:
        counts = Counter(r["action_type"] for r in split_rows)
        print(f"\n    {split_name}:")
        for at in ALL_ACTION_TYPES:
            if at in counts:
                print(f"      {at:<40} {counts[at]:>4}")

    # ── Check 3: HTML cleanliness ─────────────────────────────────────────────
    print(f"\n[3] HTML Cleanliness Check")
    for split_name, split_rows in [("Train", train_rows),
                                    ("Val",   val_rows),
                                    ("Test",  test_rows)]:
        dirty = []
        for i, r in enumerate(split_rows):
            h = r["html"]
            if (h.strip().startswith("[{")
                    or h.strip().startswith("{'type'")
                    or "image_url" in h
                    or "\\\\n" in h
                    or h.count("\\n") > 20):
                dirty.append(i)
        if dirty:
            print(f"    [FAIL] {split_name}: {len(dirty)} rows have dirty HTML")
            print(f"           Sample: {split_rows[dirty[0]]['html'][:200]}")
            all_passed = False
        else:
            print(f"    [OK] {split_name}: HTML looks clean")

    # ── Check 4: No image_url leak ────────────────────────────────────────────
    print(f"\n[4] Image URL Leak Check")
    for split_name, split_rows in [("Train", train_rows),
                                    ("Val",   val_rows),
                                    ("Test",  test_rows)]:
        leaks = [i for i, r in enumerate(split_rows) if "image_url" in r["html"]]
        if leaks:
            print(f"    [FAIL] {split_name}: {len(leaks)} rows still have image_url in HTML")
            print(f"           Tail: ...{split_rows[leaks[0]]['html'][-100:]}")
            all_passed = False
        else:
            print(f"    [OK] {split_name}: no image_url leaks")

    # ── Check 5: Prompt structure ─────────────────────────────────────────────
    print(f"\n[5] Prompt Structure Check")
    for split_name, split_rows in [("Train", train_rows),
                                    ("Val",   val_rows),
                                    ("Test",  test_rows)]:
        bad = []
        for i, r in enumerate(split_rows):
            p = r.get("prompt", [])
            if not isinstance(p, list) or len(p) != 2:
                bad.append(i); continue
            for msg in p:
                if not isinstance(msg, dict):
                    bad.append(i); break
                if "role" not in msg or "content" not in msg:
                    bad.append(i); break
                if not isinstance(msg["content"], str) or not msg["content"].strip():
                    bad.append(i); break
        if bad:
            print(f"    [FAIL] {split_name}: {len(bad)} rows with bad prompt structure")
            all_passed = False
        else:
            print(f"    [OK] {split_name}: prompt structure valid")

    # ── Check 6: Ground truth JSON validity ───────────────────────────────────
    print(f"\n[6] Ground Truth JSON Validity")
    for split_name, split_rows in [("Train", train_rows),
                                    ("Val",   val_rows),
                                    ("Test",  test_rows)]:
        bad = [i for i, r in enumerate(split_rows)
               if not _is_valid_json(r["ground_truth"])]
        if bad:
            print(f"    [FAIL] {split_name}: {len(bad)} invalid ground_truth rows")
            all_passed = False
        else:
            print(f"    [OK] {split_name}: all ground_truth valid JSON")

    # ── Check 7: Sample content preview ──────────────────────────────────────
    print(f"\n[7] Sample Content Preview (first train row)")
    if train_rows:
        r = train_rows[0]
        print(f"    action_type : {r['action_type']}")
        print(f"    task        : {r['task'][:100]}")
        print(f"    html head   : {r['html'][:200]}")
        print(f"    html tail   : ...{r['html'][-150:]}")
        print(f"    prompt[1] content snippet:")
        print(f"        {r['prompt'][1]['content'][:300]}")

    print("\n" + "="*60)
    if all_passed:
        print("ALL CHECKS PASSED — safe to save")
    else:
        print("SOME CHECKS FAILED — fix before training")
    print("="*60 + "\n")

    return all_passed


def _is_valid_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        return False


# STEP 8 — Save JSONL

def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[SAVED] {len(rows)} rows → {path}")


# MAIN

def main():
    raw_rows = load_raw(RAW_DATASET_PATH)

    processed, failed = [], []
    for i, row in enumerate(raw_rows):
        result = process_row(row)
        if result is not None:
            processed.append(result)
        else:
            failed.append(i)

    if failed:
        print(f"[WARN] {len(failed)} rows failed processing "
              f"(indices: {failed[:10]}{'...' if len(failed) > 10 else ''})")
    print(f"[OK] {len(processed)} rows successfully processed")

    labels = [r["action_type"] for r in processed]
    print(f"\n[INFO] Action type distribution in full dataset:")
    for at, cnt in sorted(Counter(labels).items(), key=lambda x: -x[1]):
        print(f"  {at:<40} {cnt:>4}")

    train_rows, val_rows, test_rows = stratified_split(processed, labels)
    print(f"\n[SPLIT] Train={len(train_rows)} | Val={len(val_rows)} | Test={len(test_rows)}")

    train_rows = oversample_train(train_rows)
    print(f"[OVERSAMPLE] Train size after oversampling: {len(train_rows)}")

    if not validate_splits(train_rows, val_rows, test_rows, processed):
        raise ValueError("Validation failed. Fix the issues above before training.")

    save_jsonl(train_rows, TRAIN_PATH)
    save_jsonl(val_rows,   VAL_PATH)
    save_jsonl(test_rows,  TEST_PATH)

    print("\n[DONE] Data preparation complete.")
    print(f"  Train : {TRAIN_PATH}")
    print(f"  Val   : {VAL_PATH}")
    print(f"  Test  : {TEST_PATH}")


if __name__ == "__main__":
    main()
