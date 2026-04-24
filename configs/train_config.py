#train_config.py

from pathlib import Path

ROOT_DIR        = Path(__file__).resolve().parent.parent

# Paths
DATA_RAW_DIR        = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR  = ROOT_DIR / "data" / "processed"
DATA_ANALYSIS_DIR   = ROOT_DIR / "data" / "analysis"
OUTPUTS_DIR         = ROOT_DIR / "outputs"
CHECKPOINTS_DIR     = OUTPUTS_DIR / "checkpoints"
FINAL_MODEL_DIR     = OUTPUTS_DIR / "final"
LOGS_DIR            = ROOT_DIR / "logs"

RAW_DATASET_PATH    = DATA_RAW_DIR    / "dataset.jsonl"
TRAIN_PATH          = DATA_PROCESSED_DIR / "train.jsonl"
VAL_PATH            = DATA_PROCESSED_DIR / "val.jsonl"
TEST_PATH           = DATA_PROCESSED_DIR / "test.jsonl"
TRAINING_LOG_PATH   = LOGS_DIR / "training_log.jsonl"

# Model
MODEL_NAME          = "unsloth/gpt-oss-20b"
LOAD_IN_4BIT        = True
MAX_SEQ_LENGTH      = 2048

# QLoRA
LORA_R              = 16
LORA_ALPHA          = 16            
LORA_DROPOUT        = 0             
LORA_BIAS           = "none"
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",    # attention layers
    "gate_proj", "up_proj", "down_proj"         # MLP layers
]

# GRPO
NUM_GENERATIONS             = 4
TEMPERATURE                 = 1.0

MAX_COMPLETION_LENGTH       = 512

# Prompt budget = MAX_SEQ_LENGTH - MAX_COMPLETION_LENGTH = 2048 - 512 = 1536.
MAX_PROMPT_LENGTH           = 1400

PER_DEVICE_TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE               = 5e-6
WARMUP_STEPS                = 50
LR_SCHEDULER_TYPE           = "linear"
OPTIM                       = "adamw_8bit"

BETA                        = 0.01

MAX_STEPS                   = 600
SAVE_STEPS                  = 100
LOGGING_STEPS               = 1

# Data Split
TRAIN_RATIO         = 0.85
VAL_RATIO           = 0.10
TEST_RATIO          = 0.05
RANDOM_SEED         = 42

# Oversampling 
OVERSAMPLE_CONFIG = {
    "wait":          3,     # 13 train rows → 39
    "hover_direct":  2,     # 34 train rows → 68
}

# Known Action Types
ALL_ACTION_TYPES = [
    "click_element_by_index",
    "input_text",
    "select_dropdown_option",
    "full_page_scroll_down",
    "full_page_scroll_up",
    "quarter_page_scroll_down",
    "quarter_page_scroll_up",
    "hover_direct",
    "switch_tab",
    "wait",
    "go_to_url",
    "go_back",
    "done",
    "close_tab",
    "open_tab",
    "send_keys",
    "extract_content",
    "get_ax_tree",
    "get_dropdown_options",
    "upload_file",
    "third_party_authentication_wait",
    "close_overlay",
]

# Actions that carry no index payload
NO_INDEX_ACTION_TYPES = {
    "go_to_url",
    "go_back",
    "wait",
    "full_page_scroll_down",
    "full_page_scroll_up",
    "quarter_page_scroll_down",
    "quarter_page_scroll_up",
    "switch_tab",
    "close_tab",
    "done",
    "third_party_authentication_wait",
}

# Reward Weights
REWARD_WEIGHTS = {
    "r7_raw_parsability":           5.0,
    "r1_schema_compliance":         1.0,
    "r2_action_exclusivity":        1.5,
    "r3_task_verb_mapping":         2.0,
    "r4_html_element_existence":    1.0,
    "r5_element_task_semantic":     1.5,
    "r6_ground_truth_faithfulness": 2.5,
}

# R3 Verb Mapping
VERB_ACTION_MAP = {
    "click_element_by_index": [
        "click", "select", "choose", "press",
        "tap", "check", "uncheck", "expand"
    ],
    "input_text": [
        "enter", "type", "input", "fill",
        "write", "provide", "give", "put"
    ],
    "full_page_scroll_down": [
        "full page scroll down", "scroll to bottom", "scroll down completely"
    ],
    "full_page_scroll_up": [
        "full page scroll up", "scroll to top", "scroll up completely"
    ],
    "quarter_page_scroll_down": [
        "quarter scroll down", "scroll down", "partial scroll down", "scroll"
    ],
    "quarter_page_scroll_up": [
        "quarter scroll up", "scroll up", "partial scroll up"
    ],
    "hover_direct": [
        "hover", "move cursor", "mouse over",
        "move the cursor", "mouseover", "mouse over"
    ],
    "switch_tab": [
        "switch tab", "change tab", "go to tab"
    ],
    "wait": [
        "wait", "pause", "sleep"
    ],
    "go_to_url": [
        "go to", "navigate", "open url", "visit"
    ],
    "go_back": [
        "go back", "navigate back", "press back"
    ],
    "select_dropdown_option": [
        "select from dropdown", "choose from dropdown",
        "interact with dropdown", "pick from dropdown"
    ],
}

# Early Stopping
EARLY_STOPPING_PATIENCE = 2
