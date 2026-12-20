import torch
from torch.amp import autocast
from model.core import GPT

# -----------------------------------------------------------------------------
context_window=1024
max_length=1024
temperature=1.0
topk=50
topp=0.95
repetition_penalty=1.2
repetition_window=64
model_path="./artifacts/planckgpt.pth"
# -----------------------------------------------------------------------------

# Initialize model
gpt = GPT({
    "device": torch.device("cuda")
})

print(f"Using device: {gpt.device}")
print(f"Model parameters: {sum(p.numel() for p in gpt.parameters()):,}")

# Load model
gpt.load(model_path)
print(f"Loaded from {model_path}")

def sample(logits, seen, temperature, topk, topp, penalty):
    """
    Sample the next token entirely on the GPU. Every shape is fixed and nothing
    is read back to the CPU, so this never waits on the GPU. Returns a [1] long
    tensor that is still on the GPU.
    """

    # Apply temperature scaling
    logits = logits / temperature

    # Penalize the tokens marked in seen (bool [vocab_size], built by the caller
    # from the recent window of tokens)
    if penalty != 1.0:
        pen = torch.where(logits < 0, logits * penalty, logits / penalty)
        logits = torch.where(seen, pen, logits)

    # Top-k filtering
    vals, idx = torch.topk(logits, topk)

    # Top-p filtering within top-k candidates: mask with -inf instead of
    # removing, which keeps the shape fixed and samples the same distribution
    if topp < 1.0:
        probs = vals.softmax(-1)
        vals = vals.masked_fill(probs.cumsum(-1) - probs >= topp, float("-inf"))

    # Sample
    return idx[torch.multinomial(vals.softmax(-1), 1)]

# Prompt
while True:
    prompt = input("Prompt: ")

    # Enable kv cache and reset previous kv caches
    gpt.kv_caches = []
    gpt.use_kv_cache = True

    with torch.inference_mode():
        current_tokens = gpt.encode(prompt)

        # Stack in case a char is made up of multiple tokens
        word_stack = []

        # Every token so far (prompt included, since this script's penalty window
        # covers the prompt too), kept on the GPU so the repetition penalty mask
        # can be built there, and the mask itself, reused every step
        token_buf = torch.empty(len(current_tokens) + max_length, dtype=torch.long, device=gpt.device)
        token_buf[:len(current_tokens)] = torch.tensor(current_tokens, dtype=torch.long, device=gpt.device)
        num_tokens = len(current_tokens)
        seen = torch.zeros(gpt.vocab_size, dtype=torch.bool, device=gpt.device)
        # Last sampled token as a [1] GPU tensor, set at the end of each step
        next_token = None

        for i in range(max_length):
            if i == 0 or len(gpt.kv_caches) == 0:
                # First iteration (or after a cache reset): process full context
                input_tensor = torch.tensor(current_tokens[-context_window:], device=gpt.device).unsqueeze(0)
            else:
                # Subsequent: only process new token, reusing the sampled token
                # that is already on the GPU instead of copying it back over
                input_tensor = next_token.view(1, 1)

            # Forward pass
            with autocast(device_type=gpt.device.type, dtype=torch.bfloat16):
                output = gpt.forward(input_tensor, last_only=True)
            logits = output[0, -1, :]

            # Mark the recent window of tokens for the repetition penalty. Same
            # window as current_tokens[-repetition_window:], which a cache reset
            # may have trimmed, so it is capped at len(current_tokens)
            if repetition_penalty != 1.0:
                window_len = min(repetition_window, len(current_tokens)) if repetition_window > 0 else len(current_tokens)
                seen.zero_()
                seen[token_buf[num_tokens - window_len:num_tokens]] = True

            next_token = sample(logits, seen, temperature, topk, topp, repetition_penalty)

            # The one GPU to CPU sync per token: needed for the eos check,
            # printing, and the Python side token list
            next_token_id = next_token.item()

            # Stop on eos token and conversation overlap
            if next_token_id == gpt.eos_token_id:
                current_tokens.pop()
                break

            # Push newest token, on the CPU side and into the GPU buffer
            current_tokens.append(next_token_id)
            token_buf[num_tokens:num_tokens + 1] = next_token
            num_tokens += 1

            # Stream output
            word_stack.append(next_token_id)
            decoded_word = gpt.decode(word_stack)

            if "\ufffd" not in decoded_word:
                print(decoded_word, end="")
                word_stack = []

            # Reset kv cache if too long
            if len(gpt.kv_caches) > 0 and gpt.kv_caches[0][0].size(2) >= context_window:
                gpt.kv_caches = []
                current_tokens = current_tokens[-context_window:]

    # Disable kv cache when done generating and clear kv cache
    gpt.use_kv_cache = False
    gpt.kv_caches = []

    print("\n")
