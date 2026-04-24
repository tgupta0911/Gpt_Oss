"""
Dataset Analysis Script for finetune_final.jsonl
Browser Automation Agent — GRPO Fine-tuning Pipeline
=====================================================
Run: python dataset_analysis.py
Output: Prints full analysis + saves dataset_analysis_report.json
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# CONFIG
DATASET_PATH = "/Users/triptigupta/Desktop/Gpt_oss/data/raw/dataset.jsonl"
REPORT_PATH  = "/Users/triptigupta/Desktop/Gpt_oss/data/analysis/dataset_stats.json"

# All valid action keys in the schema
VALID_ACTION_KEYS = [
    "click_element_by_index", "input_text", "go_to_url", "go_back",
    "wait", "switch_tab", "open_tab", "close_tab", "extract_content",
    "get_ax_tree", "send_keys", "get_dropdown_options",
    "select_dropdown_option", "full_page_scroll_down", "full_page_scroll_up",
    "quarter_page_scroll_down", "quarter_page_scroll_up",
    "third_party_authentication_wait", "close_overlay", "hover_direct",
    "upload_file", "done"
]

# HELPERS

def load_dataset(path):
    rows = []
    errors = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append({"row": i+1, "error": str(e)})
    return rows, errors


def count_tokens_approx(text):
    """Approximate token count: ~4 chars per token (GPT-style)"""
    return len(str(text)) // 4


def get_action_type(assistant_msg):
    """Extract the non-null action key from assistant message"""
    try:
        action_list = assistant_msg["content"]["action"]
        if isinstance(action_list, list) and len(action_list) > 0:
            action_dict = action_list[0]
            non_null = [k for k, v in action_dict.items() if v is not None]
            return non_null if non_null else ["__all_null__"]
    except Exception:
        pass
    # Try if content is a string
    try:
        content = assistant_msg["content"]
        if isinstance(content, str):
            parsed = json.loads(content)
            action_dict = parsed["action"][0]
            non_null = [k for k, v in action_dict.items() if v is not None]
            return non_null if non_null else ["__all_null__"]
    except Exception:
        pass
    return ["__parse_error__"]


def get_index_from_action(action_dict):
    """Extract index value if present"""
    for key in ["click_element_by_index", "input_text", "send_keys",
                "get_dropdown_options", "select_dropdown_option",
                "hover_direct", "upload_file"]:
        val = action_dict.get(key)
        if val and isinstance(val, dict) and "index" in val:
            return val["index"]
    return None


def get_html_from_row(row):
    """Extract HTML string from user message"""
    try:
        user_content = row["messages"][1]["content"]
        if isinstance(user_content, dict):
            html = user_content.get("html", "")
            return str(html)
        return str(user_content)
    except Exception:
        return ""


def get_task_from_row(row):
    """Extract task string from user message"""
    try:
        user_content = row["messages"][1]["content"]
        if isinstance(user_content, dict):
            return user_content.get("task", "")
        return ""
    except Exception:
        return ""


def get_full_prompt_text(row):
    """Get full prompt token length (system + user)"""
    try:
        sys_text  = str(row["messages"][0]["content"])
        user_text = str(row["messages"][1]["content"])
        return sys_text + user_text
    except Exception:
        return ""


def get_completion_text(row):
    """Get assistant completion text"""
    try:
        return str(row["messages"][2]["content"])
    except Exception:
        return ""


def percentile(data, p):
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    return sorted_data[min(idx, len(sorted_data)-1)]


def recommend_max_seq_length(p90):
    if p90 <= 1024:  return 1024
    elif p90 <= 2048: return 2048
    elif p90 <= 3072: return 3072
    elif p90 <= 4096: return 4096
    else:             return 8192


# ANALYSIS FUNCTIONS

def analyze_load_integrity(rows, load_errors):
    print("\n" + "="*60)
    print("  1. LOAD INTEGRITY")
    print("="*60)
    print(f"  Total rows loaded       : {len(rows)}")
    print(f"  JSON parse errors       : {len(load_errors)}")
    if load_errors:
        for e in load_errors[:5]:
            print(f"    → Row {e['row']}: {e['error']}")
    return {"total_rows": len(rows), "load_errors": len(load_errors)}


def analyze_structure(rows):
    print("\n" + "="*60)
    print("  2. MESSAGE STRUCTURE VALIDATION")
    print("="*60)

    results = {
        "has_3_messages": 0,
        "missing_system": 0,
        "missing_user": 0,
        "missing_assistant": 0,
        "malformed_rows": []
    }

    for i, row in enumerate(rows):
        msgs = row.get("messages", [])
        if len(msgs) != 3:
            results["malformed_rows"].append(i+1)
            continue
        if msgs[0].get("role") != "system":   results["missing_system"] += 1
        if msgs[1].get("role") != "user":     results["missing_user"] += 1
        if msgs[2].get("role") != "assistant": results["missing_assistant"] += 1
        else:
            results["has_3_messages"] += 1

    print(f"  Rows with 3 messages    : {results['has_3_messages']}")
    print(f"  Missing system role     : {results['missing_system']}")
    print(f"  Missing user role       : {results['missing_user']}")
    print(f"  Missing assistant role  : {results['missing_assistant']}")
    print(f"  Malformed (not 3 msgs)  : {len(results['malformed_rows'])}")
    if results["malformed_rows"]:
        print(f"    → Rows: {results['malformed_rows'][:10]}")

    return results


def analyze_action_types(rows):
    print("\n" + "="*60)
    print("  3. ACTION TYPE DISTRIBUTION")
    print("="*60)

    action_counter   = Counter()
    multi_action_rows = []
    all_null_rows    = []
    parse_error_rows = []
    schema_violations = []

    for i, row in enumerate(rows):
        try:
            assistant = row["messages"][2]
            action_types = get_action_type(assistant)

            if "__parse_error__" in action_types:
                parse_error_rows.append(i+1)
                continue
            if "__all_null__" in action_types:
                all_null_rows.append(i+1)
                continue
            if len(action_types) > 1:
                multi_action_rows.append({"row": i+1, "actions": action_types})

            for at in action_types:
                action_counter[at] += 1

            # Check schema keys
            try:
                content = assistant["content"]
                if isinstance(content, str):
                    content = json.loads(content)
                action_dict = content["action"][0]
                unknown_keys = [k for k in action_dict if k not in VALID_ACTION_KEYS]
                if unknown_keys:
                    schema_violations.append({"row": i+1, "unknown_keys": unknown_keys})
            except Exception:
                pass

        except Exception as e:
            parse_error_rows.append(i+1)

    total = sum(action_counter.values())
    print(f"\n  {'Action Type':<40} {'Count':>6}  {'%':>6}  {'Status'}")
    print(f"  {'-'*60}")
    for action, count in action_counter.most_common():
        pct = count / total * 100
        flag = "⚠️  MINORITY" if pct < 5 else ("✅" if pct >= 10 else "🔶 LOW")
        print(f"  {action:<40} {count:>6}  {pct:>5.1f}%  {flag}")

    print(f"\n  Multi-action rows (schema violation) : {len(multi_action_rows)}")
    print(f"  All-null rows                        : {len(all_null_rows)}")
    print(f"  Parse error rows                     : {len(parse_error_rows)}")
    print(f"  Unknown key violations               : {len(schema_violations)}")

    if multi_action_rows:
        print(f"\n  Multi-action row examples:")
        for r in multi_action_rows[:5]:
            print(f"    → Row {r['row']}: {r['actions']}")

    # Imbalance recommendation
    print(f"\n  IMBALANCE RECOMMENDATION:")
    minority = [(a, c) for a, c in action_counter.items() if c/total*100 < 5]
    if minority:
        print(f"  ⚠️  These action types are under 5% — consider oversampling:")
        for a, c in minority:
            print(f"     → {a}: {c} rows ({c/total*100:.1f}%)")
    else:
        print(f"  No severe class imbalance detected")

    return {
        "distribution": dict(action_counter),
        "total_actions": total,
        "multi_action_rows": len(multi_action_rows),
        "all_null_rows": len(all_null_rows),
        "parse_error_rows": len(parse_error_rows),
        "schema_violations": len(schema_violations),
        "minority_actions": [a for a, c in action_counter.items() if c/total*100 < 5]
    }


def analyze_token_lengths(rows):
    print("\n" + "="*60)
    print("  4. TOKEN LENGTH ANALYSIS")
    print("="*60)

    prompt_lengths     = []
    completion_lengths = []
    html_lengths       = []
    task_lengths       = []
    total_lengths      = []

    for row in rows:
        prompt_text     = get_full_prompt_text(row)
        completion_text = get_completion_text(row)
        html_text       = get_html_from_row(row)
        task_text       = get_task_from_row(row)

        pt  = count_tokens_approx(prompt_text)
        ct  = count_tokens_approx(completion_text)
        ht  = count_tokens_approx(html_text)
        tt  = count_tokens_approx(task_text)

        prompt_lengths.append(pt)
        completion_lengths.append(ct)
        html_lengths.append(ht)
        task_lengths.append(tt)
        total_lengths.append(pt + ct)

    def stats(data, label):
        print(f"\n  {label}:")
        print(f"    Min    : {min(data):>6} tokens")
        print(f"    Mean   : {sum(data)//len(data):>6} tokens")
        print(f"    Median : {percentile(data, 50):>6} tokens")
        print(f"    P90    : {percentile(data, 90):>6} tokens")
        print(f"    P99    : {percentile(data, 99):>6} tokens")
        print(f"    Max    : {max(data):>6} tokens")
        return {
            "min": min(data), "mean": sum(data)//len(data),
            "p50": percentile(data, 50), "p90": percentile(data, 90),
            "p99": percentile(data, 99), "max": max(data)
        }

    prompt_stats     = stats(prompt_lengths, "PROMPT (system + user)")
    completion_stats = stats(completion_lengths, "COMPLETION (assistant action)")
    html_stats       = stats(html_lengths, "HTML SNAPSHOT only")
    task_stats       = stats(task_lengths, "TASK STRING only")
    total_stats      = stats(total_lengths, "TOTAL (prompt + completion)")

    p90_prompt = percentile(prompt_lengths, 90)
    rec_seq    = recommend_max_seq_length(p90_prompt)

    print(f"\n  ─── SEQUENCE LENGTH DECISION ───")
    print(f"  P90 prompt length : {p90_prompt} tokens")
    print(f"  → Recommended max_seq_length : {rec_seq}")
    print(f"  → Recommended max_prompt_length : {rec_seq - 256}")
    print(f"  → Recommended max_completion_length : 256")

    over_limit = sum(1 for l in prompt_lengths if l > rec_seq)
    pct_over   = over_limit / len(prompt_lengths) * 100
    print(f"\n  Rows exceeding recommended max_seq_length: {over_limit} ({pct_over:.1f}%)")
    if pct_over > 10:
        print(f"More than 10% truncated — consider HTML pruning strategy")
    else:
        print(f"Truncation impact is acceptable")

    return {
        "prompt": prompt_stats, "completion": completion_stats,
        "html": html_stats, "task": task_stats, "total": total_stats,
        "recommended_max_seq_length": rec_seq,
        "pct_rows_over_limit": round(pct_over, 2)
    }


def analyze_index_distribution(rows):
    print("\n" + "="*60)
    print("  5. ELEMENT INDEX DISTRIBUTION")
    print("="*60)

    indices = []
    for row in rows:
        try:
            content = row["messages"][2]["content"]
            if isinstance(content, str):
                content = json.loads(content)
            action_dict = content["action"][0]
            idx = get_index_from_action(action_dict)
            if idx is not None:
                indices.append(idx)
        except Exception:
            pass

    if not indices:
        print("  No index-bearing actions found")
        return {}

    counter = Counter(indices)
    print(f"  Total index-bearing actions : {len(indices)}")
    print(f"  Unique indices used         : {len(counter)}")
    print(f"  Min index                   : {min(indices)}")
    print(f"  Max index                   : {max(indices)}")
    print(f"  Mean index                  : {sum(indices)//len(indices)}")
    print(f"  P90 index                   : {percentile(indices, 90)}")

    print(f"\n  Most common indices (top 10):")
    for idx, cnt in counter.most_common(10):
        print(f"    Index {idx:>4} : {cnt:>4} times")

    high_idx = [i for i in indices if i > 50]
    print(f"\n  Indices > 50 (harder to ground): {len(high_idx)} ({len(high_idx)/len(indices)*100:.1f}%)")

    return {
        "total_index_actions": len(indices),
        "unique_indices": len(counter),
        "min": min(indices), "max": max(indices),
        "p90": percentile(indices, 90),
        "high_index_pct": round(len(high_idx)/len(indices)*100, 2)
    }


def analyze_input_text_payloads(rows):
    print("\n" + "="*60)
    print("  6. INPUT_TEXT PAYLOAD ANALYSIS")
    print("="*60)

    texts = []
    for row in rows:
        try:
            content = row["messages"][2]["content"]
            if isinstance(content, str):
                content = json.loads(content)
            action_dict = content["action"][0]
            it = action_dict.get("input_text")
            if it and isinstance(it, dict) and "text" in it:
                texts.append(it["text"])
        except Exception:
            pass

    if not texts:
        print("  No input_text actions found")
        return {}

    lengths = [len(str(t)) for t in texts]
    print(f"  Total input_text actions : {len(texts)}")
    print(f"  Min text length (chars)  : {min(lengths)}")
    print(f"  Max text length (chars)  : {max(lengths)}")
    print(f"  Mean text length (chars) : {sum(lengths)//len(lengths)}")
    print(f"\n  Sample texts:")
    for t in texts[:8]:
        print(f"    → '{t}'")

    return {"count": len(texts), "min_len": min(lengths), "max_len": max(lengths)}


def analyze_task_verbs(rows):
    print("\n" + "="*60)
    print("  7. TASK VERB ANALYSIS (for R3 reward mapping)")
    print("="*60)

    verb_map = {
        "click":    ["click", "select", "choose", "press", "tap", "check", "uncheck", "toggle"],
        "input":    ["enter", "type", "input", "fill", "write", "set", "insert"],
        "scroll":   ["scroll"],
        "navigate": ["go to", "navigate", "open", "visit", "load"],
        "go_back":  ["go back", "back"],
        "wait":     ["wait"],
        "close":    ["close"],
        "switch":   ["switch"],
        "extract":  ["extract", "get", "read"],
        "other":    []
    }

    task_categories = Counter()
    unmapped_tasks  = []

    for row in rows:
        task = get_task_from_row(row).lower()
        mapped = False
        for category, verbs in verb_map.items():
            if any(v in task for v in verbs):
                task_categories[category] += 1
                mapped = True
                break
        if not mapped:
            task_categories["other"] += 1
            unmapped_tasks.append(get_task_from_row(row))

    total = sum(task_categories.values())
    print(f"\n  {'Task Category':<20} {'Count':>6}  {'%':>6}")
    print(f"  {'-'*36}")
    for cat, cnt in task_categories.most_common():
        print(f"  {cat:<20} {cnt:>6}  {cnt/total*100:>5.1f}%")

    print(f"\n  Unmapped tasks (check R3 verb list): {len(unmapped_tasks)}")
    for t in unmapped_tasks[:10]:
        print(f"    → '{t}'")

    return {
        "distribution": dict(task_categories),
        "unmapped_count": len(unmapped_tasks),
        "unmapped_examples": unmapped_tasks[:10]
    }


def analyze_ground_truth_schema(rows):
    print("\n" + "="*60)
    print("  8. GROUND TRUTH SCHEMA AUDIT")
    print("="*60)

    key_counts      = Counter()
    rows_all_keys   = 0
    rows_missing    = []
    rows_extra      = []

    for i, row in enumerate(rows):
        try:
            content = row["messages"][2]["content"]
            if isinstance(content, str):
                content = json.loads(content)
            action_dict = content["action"][0]
            present_keys = set(action_dict.keys())
            expected_keys = set(VALID_ACTION_KEYS)

            missing = expected_keys - present_keys
            extra   = present_keys - expected_keys

            if missing: rows_missing.append({"row": i+1, "missing": list(missing)})
            if extra:   rows_extra.append({"row": i+1, "extra": list(extra)})
            if not missing and not extra: rows_all_keys += 1

            for k in present_keys:
                key_counts[k] += 1
        except Exception:
            pass

    print(f"  Rows with all expected keys : {rows_all_keys}")
    print(f"  Rows with missing keys      : {len(rows_missing)}")
    print(f"  Rows with extra/unknown keys: {len(rows_extra)}")

    missing_keys_global = Counter()
    for r in rows_missing:
        for k in r["missing"]:
            missing_keys_global[k] += 1

    if missing_keys_global:
        print(f"\n  Most commonly missing keys:")
        for k, cnt in missing_keys_global.most_common(10):
            print(f"    → '{k}': missing in {cnt} rows")

    print(f"\n  Key presence across all rows:")
    for k in VALID_ACTION_KEYS:
        cnt = key_counts.get(k, 0)
        pct = cnt / len(rows) * 100
        print(f"    {k:<45} {cnt:>5} rows ({pct:>5.1f}%)")

    return {
        "rows_all_keys": rows_all_keys,
        "rows_missing_keys": len(rows_missing),
        "rows_extra_keys": len(rows_extra),
        "missing_key_details": rows_missing[:5]
    }


def generate_final_recommendations(analysis_results):
    print("\n" + "="*60)
    print("  9. FINAL TRAINING CONFIGURATION RECOMMENDATIONS")
    print("="*60)

    token = analysis_results.get("token_lengths", {})
    actions = analysis_results.get("action_types", {})

    msl = token.get("recommended_max_seq_length", 4096)
    pct_over = token.get("pct_rows_over_limit", 0)
    minority = actions.get("minority_actions", [])
    multi = actions.get("multi_action_rows", 0)
    null_rows = actions.get("all_null_rows", 0)
    total = analysis_results.get("load_integrity", {}).get("total_rows", 952)

    print("  ACTION ITEMS BEFORE TRAINING:")
    items = []
    if multi > 0:
        items.append(f"⚠️  Fix {multi} rows with multiple non-null actions")
    if null_rows > 0:
        items.append(f"⚠️  Fix {null_rows} rows with all-null actions")
    if minority:
        items.append(f"⚠️  Oversample minority actions: {minority}")
    if pct_over > 10:
        items.append(f"⚠️  {pct_over:.1f}% rows exceed max_seq_length — implement HTML truncation")
    schema_issues = analysis_results.get("schema_audit", {}).get("rows_missing_keys", 0)
    if schema_issues > 0:
        items.append(f"⚠️  {schema_issues} rows have incomplete action schemas — pad missing keys with null")

    if not items:
        items.append("Dataset looks clean — ready for training")

    for item in items:
        print(f"  {item}")

    return {"recommended_config": {"max_seq_length": msl, "max_steps": 500}}

# MAIN

def main():
    path = Path(DATASET_PATH)
    if not path.exists():
        print(f"\nFile not found: {DATASET_PATH}")
        print(f"    Place dataset.jsonl in the same directory as this script.")
        sys.exit(1)

    print("\n" + "█"*60)
    print("  DATASET ANALYSIS — Browser Automation Agent")
    print("  dataset.jsonl")
    print("█"*60)

    rows, load_errors = load_dataset(DATASET_PATH)

    results = {}
    results["load_integrity"]  = analyze_load_integrity(rows, load_errors)
    results["structure"]       = analyze_structure(rows)
    results["action_types"]    = analyze_action_types(rows)
    results["token_lengths"]   = analyze_token_lengths(rows)
    results["index_dist"]      = analyze_index_distribution(rows)
    results["input_payloads"]  = analyze_input_text_payloads(rows)
    results["task_verbs"]      = analyze_task_verbs(rows)
    results["schema_audit"]    = analyze_ground_truth_schema(rows)
    results["recommendations"] = generate_final_recommendations(results)

    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nFull report saved to: {REPORT_PATH}")
    print("█"*60 + "\n")

if __name__ == "__main__":
    main()