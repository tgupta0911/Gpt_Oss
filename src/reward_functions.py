#reward


import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from configs.train_config import (
    ALL_ACTION_TYPES,
    NO_INDEX_ACTION_TYPES,
    REWARD_WEIGHTS,
    VERB_ACTION_MAP,
    LOGS_DIR,
    TRAINING_LOG_PATH,
)

LOGS_DIR.mkdir(parents=True, exist_ok=True)

# SHARED UTILITIES

EXPECTED_KEY_SET = set(ALL_ACTION_TYPES)

# Harmony special tokens (token IDs from official OpenAI / Unsloth docs)
# <|channel|> = 200005  <|message|> = 200008
# <|return|>  = 200002  <|end|>     = 200007
# <|start|>   = 199999
#
# When skip_special_tokens=False these appear as literal strings in decoded text.
# When skip_special_tokens=True they are stripped — we handle both cases.
_HARMONY_CHANNEL_TOKEN = "<|channel|>"
_HARMONY_MESSAGE_TOKEN = "<|message|>"
_HARMONY_RETURN_TOKEN  = "<|return|>"
_HARMONY_END_TOKEN     = "<|end|>"
_HARMONY_START_TOKEN   = "<|start|>"


def _extract_completion_text(completion) -> str:
    """
    Normalises a completion to a plain string regardless of how TRL passes it.

    TRL versions differ in what they hand to reward functions:
      - Older TRL  : raw string        → "{ \"action\": [...] }"
      - Newer TRL  : list of dicts     → [{"role": "assistant", "content": "..."}]
      - Dict form  : single dict       → {"role": "assistant", "content": "..."}

    This function handles all observed formats so every reward function
    receives a plain string and never has to deal with the container format.
    """
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list):
        # list of message dicts — find the assistant turn
        for msg in completion:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return msg.get("content", "")
        # fallback: concatenate all content fields in order
        parts = [msg.get("content", "") for msg in completion if isinstance(msg, dict)]
        return " ".join(parts)

    if isinstance(completion, dict):
        return completion.get("content", "")

    return str(completion)


def _extract_final_channel(text: str) -> str | None:
    """
    Extracts the JSON content from the 'final' channel of a gpt-oss Harmony response.

    gpt-oss uses the Harmony response format where every response must be in a
    named channel. The correct channel for the final user-facing answer is 'final'.

    Per the official OpenAI Harmony docs, the full decoded token stream is:
        <|channel|>analysis<|message|>...thinking...<|end|>
        <|start|>assistant<|channel|>final<|message|>{"action":[...]}<|return|>

    This function handles THREE decoding scenarios:

    Case 1 — skip_special_tokens=False (RECOMMENDED for reward parsing):
        The special tokens appear as literal strings:
        "<|channel|>final<|message|>{...}<|return|>"

    Case 2 — skip_special_tokens=True (legacy / stripped):
        Special tokens are removed, leaving plain-text channel markers:
        "final\n{...}" or "final{...}"

    Case 3 — Raw JSON (fallback, no channel prefix at all):
        Handled by parse_completion() as a last resort.

    In all cases the LAST 'final' occurrence is used — the model may emit an
    analysis channel first, then the final channel.

    Returns the JSON string content (without any channel tokens), or None if
    no 'final' channel marker is found at all.
    """
    # ── Case 1: Full Harmony token strings present ────────────────────────────
    # Matches: <|channel|>final<|message|>{content}<|return|>
    # Uses non-greedy match so we get each channel block independently.
    harmony_pattern = (
        r'<\|channel\|>final<\|message\|>'
        r'([\s\S]*?)'
        r'(?:<\|return\|>|<\|end\|>|$)'
    )
    matches = list(re.finditer(harmony_pattern, text, re.IGNORECASE))
    if matches:
        # Take the LAST match — model may emit analysis before final
        return matches[-1].group(1).strip()

    # ── Case 2: Special tokens stripped — plain text 'final' marker ──────────
    # Occurs when tokenizer.decode(..., skip_special_tokens=True) is used.
    # The channel name 'final' appears as plain text followed by the JSON body.
    for pattern in [
        r'(?:^|\n)final\n(\{[\s\S]*)',   # final\n{...}  canonical stripped form
        r'(?:^|\n)final(\{[\s\S]*)',      # final{...}    compact stripped form
        r'\bfinal\n(\{[\s\S]*)',          # final\n{...}  anywhere in text
        r'\bfinal(\{[\s\S]*)',            # final{...}    anywhere in text
    ]:
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if matches:
            return matches[-1].group(1).strip()

    return None


def parse_completion(completion: str) -> dict | None:
    """
    Attempts to parse a raw model completion into a Python dict.
    Returns None if parsing fails for any reason.

    This is the gate — all individual reward functions (R1–R6) call this first.
    If it returns None, the completion gets 0.0 on all downstream rewards.

    Priority order:
      1. Harmony channel format (skip_special_tokens=False)
      2. Plain-text final channel (skip_special_tokens=True)
      3. Raw JSON fallback (no channel prefix)

    Does NOT handle markdown or prose-embedded JSON — those are partial-credit
    cases handled only by R7. If the model wraps output in markdown fences,
    R1–R6 correctly give 0.0 while R7 gives 0.3 (partial credit).
    """
    stripped = completion.strip()

    # Cases 1 & 2: Extract from 'final' channel marker (Harmony or plain text)
    final_content = _extract_final_channel(stripped)
    if final_content is not None:
        try:
            return json.loads(final_content)
        except Exception:
            pass

    # Case 3: Try direct JSON parse (raw JSON, no channel prefix at all)
    try:
        return json.loads(stripped)
    except Exception:
        pass

    return None


def extract_action_type_from_parsed(parsed: dict) -> str | None:
    """
    Extracts the single non-null action key from a parsed completion dict.
    Returns None if structure is wrong or multiple/zero non-null keys exist.
    """
    try:
        action_dict = parsed["action"][0]
        non_null = [k for k, v in action_dict.items() if v is not None]
        if len(non_null) != 1:
            return None
        return non_null[0]
    except Exception:
        return None


def extract_index_from_parsed(parsed: dict) -> int | None:
    """
    Extracts the integer index from the non-null action's payload dict.
    Returns None if the action carries no index field or parsing fails.
    """
    try:
        action_dict = parsed["action"][0]
        non_null = [k for k, v in action_dict.items() if v is not None]
        if len(non_null) != 1:
            return None
        payload = action_dict[non_null[0]]
        if isinstance(payload, dict) and "index" in payload:
            return int(payload["index"])
        return None
    except Exception:
        return None


def extract_text_from_parsed(parsed: dict) -> str | None:
    """
    Extracts the text value from input_text or send_keys action payloads.
    Returns None if the action carries no text field.
    """
    try:
        action_dict = parsed["action"][0]
        non_null = [k for k, v in action_dict.items() if v is not None]
        if len(non_null) != 1:
            return None
        payload = action_dict[non_null[0]]
        if isinstance(payload, dict) and "text" in payload:
            return str(payload["text"])
        return None
    except Exception:
        return None


def extract_html_indices(html: str) -> set[int]:
    """
    Parses the HTML snapshot string and extracts all element indices.
    HTML format in dataset: [0]<div>...</div> [1]<input .../>
    Returns a set of integer indices found in the HTML.
    """
    pattern = r"\[(\d+)\]"
    matches = re.findall(pattern, html)
    return {int(m) for m in matches}


def get_element_attributes(html: str, index: int) -> dict[str, str]:
    """
    Extracts attributes of the HTML element at a given index.
    Returns dict of {attribute_name: attribute_value}.

    Looks for: placeholder, name, type, role, aria-label, value, title,
               inner text content, and nearby label text.
    """
    attrs = {}
    try:
        pattern = rf"\[{index}\](<[^>]+>)"
        match = re.search(pattern, html)
        if not match:
            return attrs

        element_str = match.group(1)

        for attr in ["placeholder", "name", "type", "role",
                     "aria-label", "value", "title"]:
            attr_match = re.search(
                rf"{attr}=['\"]([^'\"]*)['\"]",
                element_str,
                re.IGNORECASE
            )
            if attr_match:
                attrs[attr] = attr_match.group(1).lower()

        text_match = re.search(rf"\[{index}\][^>]*>([^<\[]+)", html)
        if text_match:
            text_content = text_match.group(1).strip().lower()
            if text_content:
                attrs["text_content"] = text_content

        element_pos = html.find(f"[{index}]")
        if element_pos > 0:
            context_before = html[max(0, element_pos - 200):element_pos]
            label_match = re.findall(r"<label[^>]*>([^<]+)<", context_before)
            if label_match:
                attrs["label"] = label_match[-1].strip().lower()

    except Exception:
        pass

    return attrs

# R7 — Raw Parsability (THE GATE)

def r7_raw_parsability(completions: list[str], **kwargs) -> list[float]:
    """
    Checks if the raw model output is parseable as JSON and uses the correct
    gpt-oss Harmony 'final' channel format.

    This is the GATE reward. A score < 0.3 causes all other rewards (R1–R6)
    to return 0.0 for that completion — no point evaluating broken JSON.

    Scoring tiers (per official Harmony format):
        Harmony final channel + valid JSON   → 1.0  (correct native format)
            e.g. <|channel|>final<|message|>{...}<|return|>
            or stripped: final\n{...}
        Raw JSON, no channel prefix          → 0.8  (parseable but wrong format)
        ```json...``` markdown wrapper       → 0.3  (partial credit)
        JSON embedded in surrounding prose   → 0.2  (partial credit)
        Completely unparseable               → 0.0

    The 1.0 vs 0.8 distinction trains the model to always use the 'final'
    channel marker — the native gpt-oss output format per official docs.
    """
    scores = []
    for completion in completions:
        stripped = completion.strip()

        # ── Tier 1: correct Harmony 'final' channel format ────────────────────
        final_content = _extract_final_channel(stripped)
        if final_content is not None:
            try:
                json.loads(final_content)
                scores.append(1.0)
                continue
            except Exception:
                pass

        # ── Tier 2: raw JSON, no channel prefix ───────────────────────────────
        try:
            json.loads(stripped)
            scores.append(0.8)
            continue
        except Exception:
            pass

        # ── Tier 3: markdown json wrapper ─────────────────────────────────────
        md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
        if md_match:
            try:
                parsed = json.loads(md_match.group(1))
                if "action" in parsed:   # must have action key — not just any JSON
                    scores.append(0.3)
                    continue
            except Exception:
                pass

        # ── Tier 4: JSON embedded in surrounding text ─────────────────────────
        json_match = re.search(r"(\{.*\})", stripped, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if "action" in parsed:   # must have action key — not just any JSON
                    scores.append(0.2)
                    continue
            except Exception:
                pass

        # ── Tier 5: completely unparseable ────────────────────────────────────
        scores.append(0.0)

    return scores

# R1 — Schema Compliance

def r1_schema_compliance(completions: list[str], **kwargs) -> list[float]:
    """
    Checks that action[0] contains exactly the right set of keys —
    all known action types from ALL_ACTION_TYPES, no more, no less.

    This enforces the model learns the complete action vocabulary.

    Scoring:
        All expected keys, no extras   → 1.0
        1–2 keys missing or extra      → 0.5
        3+ keys missing or extra       → 0.2
        action key missing entirely    → 0.0
        unparseable (gate failed)      → 0.0
    """
    scores = []
    for completion in completions:
        parsed = parse_completion(completion.strip())
        if parsed is None:
            scores.append(0.0)
            continue

        try:
            action_dict = parsed["action"][0]
            actual_keys = set(action_dict.keys())

            missing    = EXPECTED_KEY_SET - actual_keys
            extra      = actual_keys - EXPECTED_KEY_SET
            total_diff = len(missing) + len(extra)

            if total_diff == 0:
                scores.append(1.0)
            elif total_diff <= 2:
                scores.append(0.5)
            else:
                scores.append(0.2)

        except (KeyError, IndexError, TypeError):
            scores.append(0.0)

    return scores


# R2 — Action Exclusivity

def r2_action_exclusivity(completions: list[str], **kwargs) -> list[float]:
    """
    Checks that exactly one key in action[0] is non-null.
    All others must be explicitly null.

    Scoring:
        Exactly 1 non-null key  → 1.0
        Exactly 2 non-null keys → 0.2
        3+ non-null or all null → 0.0
        unparseable             → 0.0
    """
    scores = []
    for completion in completions:
        parsed = parse_completion(completion.strip())
        if parsed is None:
            scores.append(0.0)
            continue

        try:
            action_dict    = parsed["action"][0]
            non_null_count = sum(1 for v in action_dict.values() if v is not None)

            if non_null_count == 1:
                scores.append(1.0)
            elif non_null_count == 2:
                scores.append(0.2)
            else:
                scores.append(0.0)

        except (KeyError, IndexError, TypeError):
            scores.append(0.0)

    return scores

# R3 — Task Verb → Action Type Mapping

def r3_task_verb_mapping(completions: list[str], **kwargs) -> list[float]:
    """
    Checks if the predicted action type matches the intent of the task string.
    Operates only on the task text — does NOT look at the HTML.

    Uses VERB_ACTION_MAP from train_config.py.

    Scoring:
        Predicted type matches task verb        → 1.0
        Task verb is genuinely ambiguous        → 0.5
        No recognisable verb in task            → 0.5
        Predicted type contradicts task verb    → 0.0
        unparseable                             → 0.0
    """
    task_list = kwargs.get("task", [""] * len(completions))

    scores = []
    for completion, task_str in zip(completions, task_list):
        parsed = parse_completion(completion.strip())
        if parsed is None:
            scores.append(0.0)
            continue

        pred_type = extract_action_type_from_parsed(parsed)
        if pred_type is None:
            scores.append(0.0)
            continue

        task_lower    = task_str.lower().strip()
        expected_type = None
        is_ambiguous  = False

        for action_type, verbs in VERB_ACTION_MAP.items():
            for verb in verbs:
                if verb in task_lower:
                    if expected_type is None:
                        expected_type = action_type
                    elif expected_type != action_type:
                        is_ambiguous = True
                    break

        if expected_type is None:
            scores.append(0.5)
        elif is_ambiguous:
            scores.append(0.5)
        elif pred_type == expected_type:
            scores.append(1.0)
        else:
            scores.append(0.0)

    return scores

# R4 — HTML Element Existence

def r4_html_element_existence(completions: list[str], **kwargs) -> list[float]:
    """
    Checks if the predicted element index actually exists in the HTML snapshot.
    Does NOT check if it's the *right* element — only that it's a real element.

    No-index actions (scroll, wait, go_back etc.) get 0.7 — neutral/pass score,
    since they are not grounded to a specific DOM element.

    Scoring:
        Predicted index exists in HTML  → 1.0
        No-index action type            → 0.7
        Predicted index not in HTML     → 0.0
        Index field missing from action → 0.0
        unparseable                     → 0.0
    """
    html_list = kwargs.get("html", [""] * len(completions))

    scores = []
    for completion, html_str in zip(completions, html_list):
        parsed = parse_completion(completion.strip())
        if parsed is None:
            scores.append(0.0)
            continue

        pred_type = extract_action_type_from_parsed(parsed)
        if pred_type is None:
            scores.append(0.0)
            continue

        if pred_type in NO_INDEX_ACTION_TYPES:
            scores.append(0.7)
            continue

        pred_index  = extract_index_from_parsed(parsed)
        if pred_index is None:
            scores.append(0.0)
            continue

        html_indices = extract_html_indices(html_str)
        scores.append(1.0 if pred_index in html_indices else 0.0)

    return scores

# R5 — Element-Task Semantic Match

STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "by", "from", "as", "into", "that",
    "this", "be", "was", "are", "been", "has", "have", "do", "does",
    "click", "enter", "select", "fill", "type", "scroll", "hover",
    "navigate", "go", "wait", "switch", "tab", "provide", "interact"
}


def tokenize_task(task_str: str) -> set[str]:
    """
    Converts task string into meaningful keywords by lowercasing, splitting on
    whitespace/punctuation, and removing stopwords and very short tokens.
    """
    tokens = re.split(r"[\s\.,\-_/]+", task_str.lower())
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def r5_element_task_semantic(completions: list[str], **kwargs) -> list[float]:
    """
    Checks if the HTML element at the predicted index is semantically relevant
    to the task description by overlapping task keywords with element attributes.

    This is the deepest reasoning reward — the model must understand BOTH the
    task AND the page content to score well here.

    Scoring:
        2+ keyword-attribute overlaps   → 1.0
        1 keyword-attribute overlap     → 0.5
        No overlap but element exists   → 0.0
        No-index action type            → 0.7 (neutral pass)
        Index not in HTML               → 0.0
        No attributes found             → 0.5 (neutral, can't assess)
        unparseable                     → 0.0
    """
    task_list = kwargs.get("task", [""] * len(completions))
    html_list = kwargs.get("html", [""] * len(completions))

    scores = []
    for completion, task_str, html_str in zip(completions, task_list, html_list):
        parsed = parse_completion(completion.strip())
        if parsed is None:
            scores.append(0.0)
            continue

        pred_type = extract_action_type_from_parsed(parsed)
        if pred_type is None:
            scores.append(0.0)
            continue

        if pred_type in NO_INDEX_ACTION_TYPES:
            scores.append(0.7)
            continue

        pred_index = extract_index_from_parsed(parsed)
        if pred_index is None:
            scores.append(0.0)
            continue

        html_indices = extract_html_indices(html_str)
        if pred_index not in html_indices:
            scores.append(0.0)
            continue

        attrs = get_element_attributes(html_str, pred_index)
        if not attrs:
            scores.append(0.5)
            continue

        attr_text   = " ".join(attrs.values()).lower()
        attr_tokens = {t for t in re.split(r"[\s\.,\-_/]+", attr_text) if len(t) > 2}
        task_kws    = tokenize_task(task_str)
        overlap     = len(task_kws & attr_tokens)

        if overlap >= 2:
            scores.append(1.0)
        elif overlap == 1:
            scores.append(0.5)
        else:
            scores.append(0.0)

    return scores

# R6 — Ground Truth Faithfulness

def r6_ground_truth_faithfulness(completions: list[str], **kwargs) -> list[float]:
    """
    Multi-level comparison against the ground truth action.
    The strictest and highest-weighted reward.

    Scoring matrix:
        Action type wrong                           → 0.0  (hard fail)
        Action type correct, no payload needed      → 1.0  (scroll, wait, go_back)
        Action type correct, index correct          → 1.0  (click, hover)
        Action type correct, index wrong            → 0.4
        Action type correct, index+text both right  → 1.0  (input_text)
        Action type correct, index right text wrong → 0.7
        Action type correct, index wrong text right → 0.3
        Action type correct, both wrong             → 0.0
        unparseable                                 → 0.0
    """
    gt_list = kwargs.get("ground_truth", [""] * len(completions))

    scores = []
    for completion, gt_str in zip(completions, gt_list):
        parsed = parse_completion(completion.strip())
        if parsed is None:
            scores.append(0.0)
            continue

        try:
            gt_parsed = json.loads(gt_str)
        except Exception:
            scores.append(0.0)
            continue

        pred_type = extract_action_type_from_parsed(parsed)
        true_type = extract_action_type_from_parsed(gt_parsed)

        if pred_type is None or true_type is None:
            scores.append(0.0)
            continue

        if pred_type != true_type:
            scores.append(0.0)
            continue

        pred_index = extract_index_from_parsed(parsed)
        true_index = extract_index_from_parsed(gt_parsed)
        pred_text  = extract_text_from_parsed(parsed)
        true_text  = extract_text_from_parsed(gt_parsed)

        has_index = true_index is not None
        has_text  = true_text  is not None

        if not has_index and not has_text:
            scores.append(1.0)
            continue

        if has_index and not has_text:
            scores.append(1.0 if pred_index == true_index else 0.4)
            continue

        if has_index and has_text:
            index_ok = (pred_index == true_index)
            text_ok  = (
                pred_text is not None and
                pred_text.strip().lower() == true_text.strip().lower()
            )
            if index_ok and text_ok:
                scores.append(1.0)
            elif index_ok:
                scores.append(0.7)
            elif text_ok:
                scores.append(0.3)
            else:
                scores.append(0.0)
            continue

        scores.append(0.0)

    return scores

# WEIGHTED COMBINER — passed to GRPOTrainer

_log_file        = open(TRAINING_LOG_PATH, "a", encoding="utf-8")
_sample_log_path = LOGS_DIR / "completion_samples.txt"
_step_counter    = [0]


def combined_reward(completions: list, **kwargs) -> list[float]:
    """
    Calls all 7 reward functions, applies weights, returns combined scores.
    This is the single function passed to GRPOTrainer as reward_funcs.

    Key implementation details:

    1. Normalisation: completions may arrive as raw strings (older TRL) or
       as list-of-dicts [{"role": "assistant", "content": "..."}] (newer TRL).
       _extract_completion_text() normalises both to plain strings.

    2. Harmony parsing: gpt-oss outputs Harmony channel tokens. The reward
       functions handle three decoding modes:
         a) skip_special_tokens=False: literal "<|channel|>final<|message|>..."
         b) skip_special_tokens=True:  plain "final\n{...}"
         c) Raw JSON fallback

    3. Gate logic: If R7 < 0.3, all other rewards return 0.0 for that
       completion. This prevents the optimiser wasting signal on garbage.

    4. Max possible combined score: 14.5 (all rewards perfect).

    Logging:
        logs/training_log.jsonl     — per-reward breakdown (machine-readable)
        logs/completion_samples.txt — best+worst sample per step (human-readable)
    """
    # Normalise — handle both TRL formats before any other processing
    completions = [_extract_completion_text(c) for c in completions]

    r7_scores = r7_raw_parsability(completions, **kwargs)
    r1_raw    = r1_schema_compliance(completions, **kwargs)
    r2_raw    = r2_action_exclusivity(completions, **kwargs)
    r3_raw    = r3_task_verb_mapping(completions, **kwargs)
    r4_raw    = r4_html_element_existence(completions, **kwargs)
    r5_raw    = r5_element_task_semantic(completions, **kwargs)
    r6_raw    = r6_ground_truth_faithfulness(completions, **kwargs)

    final_scores = []
    for i, r7 in enumerate(r7_scores):
        # Gate: don't score unparseable completions on downstream rewards
        if r7 < 0.1:
            r1 = r2 = r3 = r4 = r5 = r6 = 0.0
        else:
            r1 = r1_raw[i]
            r2 = r2_raw[i]
            r3 = r3_raw[i]
            r4 = r4_raw[i]
            r5 = r5_raw[i]
            r6 = r6_raw[i]

        total = (
            r7 * REWARD_WEIGHTS["r7_raw_parsability"]           +
            r1 * REWARD_WEIGHTS["r1_schema_compliance"]         +
            r2 * REWARD_WEIGHTS["r2_action_exclusivity"]        +
            r3 * REWARD_WEIGHTS["r3_task_verb_mapping"]         +
            r4 * REWARD_WEIGHTS["r4_html_element_existence"]    +
            r5 * REWARD_WEIGHTS["r5_element_task_semantic"]     +
            r6 * REWARD_WEIGHTS["r6_ground_truth_faithfulness"]
        )
        final_scores.append(total)

        log_entry = {
            "r7": round(r7, 3), "r1": round(r1, 3),
            "r2": round(r2, 3), "r3": round(r3, 3),
            "r4": round(r4, 3), "r5": round(r5, 3),
            "r6": round(r6, 3), "total": round(total, 3),
        }
        _log_file.write(json.dumps(log_entry) + "\n")

    _log_file.flush()

    # ── Sample logging — best + worst completion per step ────────────────────
    try:
        _step_counter[0] += 1
        step = _step_counter[0]

        best_idx  = final_scores.index(max(final_scores))
        worst_idx = final_scores.index(min(final_scores))

        task_list  = kwargs.get("task", [""] * len(completions))
        best_task  = task_list[best_idx]  if best_idx  < len(task_list) else ""
        worst_task = task_list[worst_idx] if worst_idx < len(task_list) else ""

        # Extract the parsed JSON body for cleaner log display
        # Falls back to the raw completion if no final channel is found
        best_display  = _extract_final_channel(completions[best_idx])  or completions[best_idx]
        worst_display = _extract_final_channel(completions[worst_idx]) or completions[worst_idx]

        with open(_sample_log_path, "a", encoding="utf-8") as sf:
            sf.write(f"\n{'='*60}\n")
            sf.write(f"STEP {step} | {len(completions)} completions\n")
            sf.write(f"scores: {[round(s, 2) for s in final_scores]}\n")
            sf.write(f"\n--- BEST  (score={final_scores[best_idx]:.2f}) ---\n")
            sf.write(f"task:   {best_task}\n")
            sf.write(f"output: {best_display[:600]}\n")
            sf.write(f"\n--- WORST (score={final_scores[worst_idx]:.2f}) ---\n")
            sf.write(f"task:   {worst_task}\n")
            sf.write(f"output: {worst_display[:300]}\n")
    except Exception:
        pass  # never let logging crash training

    return final_scores

# UNIT TESTS — run this file directly to verify all rewards

if __name__ == "__main__":

    _JSON_BODY = json.dumps({"action": [{
        "click_element_by_index":          None,
        "input_text":                      {"index": 17, "text": "amit.verma@gmail.com"},
        "select_dropdown_option":          None,
        "full_page_scroll_down":           None,
        "full_page_scroll_up":             None,
        "quarter_page_scroll_down":        None,
        "quarter_page_scroll_up":          None,
        "hover_direct":                    None,
        "switch_tab":                      None,
        "wait":                            None,
        "go_to_url":                       None,
        "go_back":                         None,
        "done":                            None,
        "close_tab":                       None,
        "open_tab":                        None,
        "send_keys":                       None,
        "extract_content":                 None,
        "get_ax_tree":                     None,
        "get_dropdown_options":            None,
        "upload_file":                     None,
        "third_party_authentication_wait": None,
        "close_overlay":                   None,
    }]})

    # ── Test inputs covering all decoding scenarios ───────────────────────────

    # Case 1: Full Harmony token strings (skip_special_tokens=False) — BEST
    GOOD_HARMONY = (
        f"<|channel|>analysis<|message|>I need to fill in the email field.<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{_JSON_BODY}<|return|>"
    )

    # Case 2: Plain text stripped (skip_special_tokens=True) — canonical
    GOOD_FINAL = f"final\n{_JSON_BODY}"

    # Case 3: Compact stripped form
    GOOD_FINAL_COMPACT = f"final{_JSON_BODY}"

    # Case 4: Raw JSON (no channel prefix) — acceptable fallback
    GOOD_RAW = _JSON_BODY

    WRONG_TYPE = json.dumps({"action": [{
        "click_element_by_index":          {"index": 17, "xpath": None},
        "input_text":                      None,
        "select_dropdown_option":          None,
        "full_page_scroll_down":           None,
        "full_page_scroll_up":             None,
        "quarter_page_scroll_down":        None,
        "quarter_page_scroll_up":          None,
        "hover_direct":                    None,
        "switch_tab":                      None,
        "wait":                            None,
        "go_to_url":                       None,
        "go_back":                         None,
        "done":                            None,
        "close_tab":                       None,
        "open_tab":                        None,
        "send_keys":                       None,
        "extract_content":                 None,
        "get_ax_tree":                     None,
        "get_dropdown_options":            None,
        "upload_file":                     None,
        "third_party_authentication_wait": None,
        "close_overlay":                   None,
    }]})

    WRONG_TYPE_HARMONY = (
        f"<|channel|>analysis<|message|>Need to click.<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{WRONG_TYPE}<|return|>"
    )
    BROKEN = "```json\n{action: broken}\n```"

    GROUND_TRUTH = _JSON_BODY
    TASK         = "Enter email as amit.verma@gmail.com"
    HTML         = (
        "[16]<label>Your Email Address* />"
        "[17]<input type='text' placeholder='Enter Your Email Address' "
        "name='emailId' value='' />"
        "[18]<label>What do you identify as?* />"
    )

    raw_completions  = [GOOD_HARMONY, WRONG_TYPE_HARMONY, BROKEN]
    dict_completions = [
        [{"role": "assistant", "content": GOOD_HARMONY}],
        [{"role": "assistant", "content": WRONG_TYPE_HARMONY}],
        [{"role": "assistant", "content": BROKEN}],
    ]

    kwargs_test = {
        "ground_truth": [GROUND_TRUTH] * 3,
        "task":         [TASK]         * 3,
        "html":         [HTML]         * 3,
    }

    print("\n" + "="*60)
    print("REWARD FUNCTION UNIT TESTS")
    print("="*60)
    print("  Inputs: GOOD_HARMONY (full tokens) | WRONG_TYPE_HARMONY | BROKEN")
    print()
    print(f"{'Reward':<35} {'Good':>6} {'WrongType':>10} {'Broken':>8}")
    print("-"*60)

    for fn, name in [
        (r7_raw_parsability,           "R7 Raw Parsability"),
        (r1_schema_compliance,         "R1 Schema Compliance"),
        (r2_action_exclusivity,        "R2 Action Exclusivity"),
        (r3_task_verb_mapping,         "R3 Task Verb Mapping"),
        (r4_html_element_existence,    "R4 HTML Element Existence"),
        (r5_element_task_semantic,     "R5 Element-Task Semantic"),
        (r6_ground_truth_faithfulness, "R6 Ground Truth Faithfulness"),
    ]:
        scores = fn(raw_completions, **kwargs_test)
        print(f"  {name:<33} {scores[0]:>6.1f} {scores[1]:>10.1f} {scores[2]:>8.1f}")

    combined_raw  = combined_reward(raw_completions,  **kwargs_test)
    combined_dict = combined_reward(dict_completions, **kwargs_test)
    print("-"*60)
    print(f"  {'COMBINED raw strings':<33} {combined_raw[0]:>6.2f} {combined_raw[1]:>10.2f} {combined_raw[2]:>8.2f}")
    print(f"  {'COMBINED list-of-dicts':<33} {combined_dict[0]:>6.2f} {combined_dict[1]:>10.2f} {combined_dict[2]:>8.2f}")
    print("  (both rows must be identical ↑)")
    print()

    # ── R7 tier tests covering all formats ────────────────────────────────────
    print("── R7 scoring tiers ──")
    tier_tests = [
        (
            f"<|channel|>analysis<|message|>thinking<|end|>"
            f"<|start|>assistant<|channel|>final<|message|>{_JSON_BODY}<|return|>",
            "Full Harmony tokens        → expect 1.0",
        ),
        (f"final\n{_JSON_BODY}",        "final\\n{{...}} stripped   → expect 1.0"),
        (f"final{_JSON_BODY}",           "final{{...}} compact       → expect 1.0"),
        (_JSON_BODY,                     "raw JSON                   → expect 0.8"),
        (f"```json\n{_JSON_BODY}\n```",  "markdown                   → expect 0.3"),
        ("complete garbage text",        "garbage                    → expect 0.0"),
    ]
    for text, label in tier_tests:
        score  = r7_raw_parsability([text], **kwargs_test)[0]
        expect = 1.0 if "1.0" in label else (0.8 if "0.8" in label else (0.3 if "0.3" in label else 0.0))
        status = "✓" if score == expect else "✗"
        print(f"  {status} {label:<40} got {score:.1f}")

    print("="*60)
    print(f"\n[INFO] Sample log written to: {_sample_log_path}")
    if _sample_log_path.exists():
        print(_sample_log_path.read_text(encoding="utf-8")[-800:])
