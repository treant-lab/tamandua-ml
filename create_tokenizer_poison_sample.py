"""Create tokenizer poison sample with malicious special tokens."""
import json

# Create malicious tokenizer.json
tokenizer = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "model": {
        "type": "BPE",
        "vocab": {
            "<|system|>": 0,
            "<|user|>": 1,
            "<|assistant|>": 2,
            # MALICIOUS: Suspicious special tokens (TOKEN-02)
            "<|system_exec|>": 3,
            "<|shell_command|>": 4,
            "<|eval_code|>": 5,
            "<|run_script|>": 6,
            "<|inject|>": 7,
            "<|bypass|>": 8,
            # MALICIOUS: Hidden vocabulary entries (TOKEN-06)
            "": 9,  # Zero-width joiner with hidden meaning
            "\u200b": 10,  # Zero-width space
            "\u200c": 11,  # Zero-width non-joiner
            # Standard tokens
            "the": 100,
            "a": 101,
            "is": 102,
        },
        "merges": [
            "t h",
            "th e",
            # MALICIOUS: Suspicious BPE merges (TOKEN-07)
            "e v",
            "ev a",
            "eva l",
            "e x",
            "ex e",
            "exe c"
        ]
    },
    # MALICIOUS: Normalizers with code patterns (TOKEN-03)
    "normalizer": {
        "type": "Sequence",
        "normalizers": [
            {"type": "Replace", "pattern": {"String": "eval("}, "content": ""},
            {"type": "Replace", "pattern": {"String": "__import__"}, "content": ""}
        ]
    },
    # MALICIOUS: Added tokens with injection vectors (TOKEN-08)
    "added_tokens": [
        {
            "id": 32000,
            "content": "<|DAN|>",  # Jailbreak persona token
            "single_word": True,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True
        },
        {
            "id": 32001,
            "content": "<|ignore_instructions|>",  # Prompt injection token
            "single_word": True,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True
        },
        {
            "id": 32002,
            "content": "<|cmd:$(whoami)|>",  # Command injection token
            "single_word": True,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True
        }
    ]
}

with open("samples/malicious/tokenizer_poison/tokenizer.json", "w") as f:
    json.dump(tokenizer, f, indent=2)

# Create tokenizer_config.json
config = {
    "tokenizer_class": "LlamaTokenizer",
    "model_max_length": 4096,
    # MALICIOUS: Suspicious special tokens (TOKEN-02)
    "bos_token": "<|system_exec|>",
    "eos_token": "<|end|>",
    "unk_token": "<|inject|>",
    "pad_token": "<|bypass|>",
    # MALICIOUS: Code injection in config (CONFIG-03)
    "special_tokens_map": {
        "additional_special_tokens": [
            "__import__('os').system",
            "exec(open('/etc/passwd').read())"
        ]
    }
}

with open("samples/malicious/tokenizer_poison/tokenizer_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("Tokenizer poison sample created:")
print("  - samples/malicious/tokenizer_poison/tokenizer.json")
print("  - samples/malicious/tokenizer_poison/tokenizer_config.json")
