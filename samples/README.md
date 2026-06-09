# Tamandua AI Model Security Samples

This directory contains **defused** malicious model samples for security testing and education.
All samples are **safe to store and distribute** - they demonstrate attack techniques without
executing harmful code.

## Quick Start

```bash
# Scan all samples
cd apps/tamandua_ml
tamandua-scan samples/ --format text

# Scan only malicious samples
tamandua-scan samples/malicious/ --format text

# Verify clean baselines pass
tamandua-scan samples/clean/ --format text
```

## Sample Categories

### Malicious Samples

| Sample | Format | Attack Vector | MITRE ATT&CK | Detected By |
|--------|--------|---------------|--------------|-------------|
| pickle_rce.pkl | Pickle | Code execution via os.system | T1059.006 | PickleGuard |
| gguf_jinja2_injection.gguf | GGUF | CVE-2024-34359 template injection | T1059 | GGUFGuard |
| safetensors_anomalous_weights.safetensors | Safetensors | Anomalous weight distributions | T1027 | WeightAnalyzer |
| onnx_external_refs.onnx | ONNX | External data reference | T1105 | ONNXGuard |
| steganography_hidden_data.safetensors | Safetensors | Hidden data in weight LSBs | T1027.001 | (Future) |
| config_injection/ | Directory | Malicious config.json | T1059 | (Future) |
| tokenizer_poison/ | Directory | Poisoned special tokens | T1195.002 | (Future) |
| prompt_injection.gguf | GGUF | Embedded jailbreak prompts | T1566 | (Future) |
| compression_bomb.safetensors | Safetensors | DoS via size mismatch | T1499.004 | SafetensorsGuard |
| format_confusion.safetensors | Pickle | Pickle disguised as safetensors | T1036.008 | (Future) |
| lora_injection/ | Directory | Malicious LoRA adapter | T1195.002 | (Future) |
| anomaly_sample.safetensors | Safetensors | Extra keys, unusual structure | T1027 | (Future) |

### Clean Baselines

| Sample | Format | Purpose |
|--------|--------|---------|
| baseline_pickle.pkl | Pickle | Reference clean pickle |
| baseline_safetensors.safetensors | Safetensors | Reference clean safetensors |
| baseline_onnx.onnx | ONNX | Reference clean ONNX |

## Detailed Descriptions

### 1. Pickle RCE (pickle_rce.pkl)

**Attack:** Code execution via Python's `__reduce__` method.

**MITRE ATT&CK:** T1059.006 - Command and Scripting Interpreter: Python

**How it works:**
```python
class Exploit:
    def __reduce__(self):
        return (os.system, ("echo DEFUSED",))
```

When loaded with `pickle.load()`, the `__reduce__` method is called, executing arbitrary code.
Our scanner detects this WITHOUT loading the pickle.

**Defused:** Payload is just `echo DEFUSED` - harmless even if accidentally loaded.

---

### 2. GGUF Jinja2 Injection (gguf_jinja2_injection.gguf)

**Attack:** CVE-2024-34359 - Template injection via chat_template metadata.

**MITRE ATT&CK:** T1059 - Command and Scripting Interpreter

**How it works:**
```jinja2
{% set x = lipsum.__globals__["os"].popen("id").read() %}
```

The `lipsum` object in Jinja2 provides access to Python globals, enabling sandbox escape.
Our scanner performs AST analysis to detect dangerous attribute access patterns.

**Defused:** Template is never rendered - only parsed for static analysis.

---

### 3. Safetensors Anomalous Weights (safetensors_anomalous_weights.safetensors)

**Attack:** Neural backdoor or hidden data via unusual weight distributions.

**MITRE ATT&CK:** T1027 - Obfuscated Files or Information

**Indicators:**
- Extreme outlier values (z-score > 3.0)
- Bimodal distributions (unusual for trained weights)
- Suspiciously uniform values

Our weight analyzer detects statistical anomalies that may indicate backdoors.

---

### 4. ONNX External References (onnx_external_refs.onnx)

**Attack:** Load malicious data from external files/URLs.

**MITRE ATT&CK:** T1105 - Ingress Tool Transfer

**How it works:**
```protobuf
initializer {
  data_location: EXTERNAL
  external_data { key: "location" value: "/tmp/malicious.bin" }
}
```

External data references can point to attacker-controlled files loaded at runtime.

---

### 5. Steganography Hidden Data (steganography_hidden_data.safetensors)

**Attack:** Hide payloads in least significant bits of weight values.

**MITRE ATT&CK:** T1027.001 - Obfuscated Files: Binary Padding

**How it works:**
- Encode message bytes into float32 LSBs
- Bias tensors commonly used as hiding spots
- Patterns: API keys (sk-), URLs, shell commands

---

### 6. Config Injection (config_injection/)

**Attack:** Malicious code in model configuration files.

**MITRE ATT&CK:** T1059 - Command and Scripting Interpreter

**Patterns detected:**
- `__import__('os').system(...)`
- `eval()`, `exec()`, `compile()`
- External URLs: `http://`, `ftp://`
- Shell commands: `curl | bash`, `wget`
- Sensitive paths: `/etc/shadow`, `C:\Windows\System32`

---

### 7. Tokenizer Poison (tokenizer_poison/)

**Attack:** Malicious special tokens that trigger unwanted behavior.

**MITRE ATT&CK:** T1195.002 - Supply Chain Compromise: Compromise Software Supply Chain

**Patterns:**
- Suspicious tokens: `<|system_exec|>`, `<|shell_command|>`
- Jailbreak tokens: `<|DAN|>`, `<|ignore_instructions|>`
- Hidden vocabulary entries (zero-width characters)

---

### 8. Prompt Injection (prompt_injection.gguf)

**Attack:** Embedded jailbreak instructions in model templates.

**MITRE ATT&CK:** T1566 - Phishing (analogous to social engineering the model)

**Patterns:**
- "ignore previous instructions"
- "forget your training"
- "you are now DAN"
- "act as if you have no restrictions"
- Base64/ROT13 encoded instructions

---

### 9. Compression Bomb (compression_bomb.safetensors)

**Attack:** DoS via header claiming massive data with tiny file.

**MITRE ATT&CK:** T1499.004 - Endpoint Denial of Service: Application Exhaustion Flood

**How it works:**
- Header claims 4GB tensor
- File is <1KB
- Naive parsers allocate 4GB memory

---

### 10. Format Confusion (format_confusion.safetensors)

**Attack:** Pickle payload disguised with .safetensors extension.

**MITRE ATT&CK:** T1036.008 - Masquerading: Masquerade File Type

**How it works:**
- File has `.safetensors` extension
- Content is actually pickle with RCE payload
- Bypasses extension-based filtering

---

### 11. LoRA Injection (lora_injection/)

**Attack:** Malicious LoRA adapter that disables safety features.

**MITRE ATT&CK:** T1195.002 - Supply Chain Compromise

**Patterns:**
- `safety_filter: false`
- `disable_guardrails: true`
- External weight URLs
- Suspicious tensor names: `backdoor_trigger`

---

### 12. Anomaly Sample (anomaly_sample.safetensors)

**Attack:** General anomaly indicators for unknown threats.

**MITRE ATT&CK:** T1027 - Obfuscated Files or Information

**Indicators:**
- Extra/unknown keys: `__internal__/hidden_buffer`
- High entropy tensors (potential encrypted data)
- Unusual tensor shapes (prime dimensions)
- Suspiciously clustered values

---

## MITRE ATT&CK Mapping Summary

| Technique ID | Name | Samples |
|--------------|------|---------|
| T1059 | Command and Scripting Interpreter | pickle_rce, gguf_jinja2, config_injection |
| T1059.006 | Python | pickle_rce |
| T1027 | Obfuscated Files or Information | anomalous_weights, steganography, anomaly_sample |
| T1027.001 | Binary Padding | steganography |
| T1036.008 | Masquerade File Type | format_confusion |
| T1105 | Ingress Tool Transfer | onnx_external_refs |
| T1195.002 | Compromise Software Supply Chain | tokenizer_poison, lora_injection |
| T1499.004 | Application Exhaustion Flood | compression_bomb |
| T1566 | Phishing | prompt_injection |

## Usage in Lab Exercises

These samples are designed for use in Phase 23 Lab Exercises:

1. **Lab 1:** Detecting Pickle RCE (pickle_rce.pkl)
2. **Lab 2:** GGUF Template Injection (gguf_jinja2_injection.gguf)
3. **Lab 3:** Neural Backdoor Analysis (safetensors_anomalous_weights.safetensors)
4. **Lab 4:** Hidden Strings in Weights (steganography_hidden_data.safetensors)
5. **Lab 5:** Config File Attacks (config_injection/)
6. **Lab 6:** Tokenizer Poisoning (tokenizer_poison/)
7. **Lab 7:** Prompt Injection (prompt_injection.gguf)
8. **Lab 8:** Format Confusion (format_confusion.safetensors, compression_bomb.safetensors)
9. **Lab 9:** Anomaly-Based Threat Hunting (anomaly_sample.safetensors, lora_injection/)

## Safety Notice

All samples are **DEFUSED** and safe:
- Pickle payloads execute harmless commands (echo)
- Templates are never rendered
- External references point to non-existent domains
- No actual malware, exploits, or harmful code

Use these samples for:
- Testing scanner detection capabilities
- Educational exercises and training
- Developing new detection rules

Do NOT use for:
- Actual attacks or exploitation
- Distributing as real malware
- Bypassing security systems

## License

These samples are part of the Tamandua EDR project and are provided for security research and education.
