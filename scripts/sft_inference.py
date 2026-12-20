import time
import torch
from torch.amp import autocast
from model.core import GPT
from data.finetune_mix import USER_PREFIX, ASSISTANT_PREFIX, STOP_STRING, EOS

# -----------------------------------------------------------------------------
context_window=1024
max_length=384
temperature=0.6
topk=50
topp=0.9
repetition_penalty=1.15
repetition_window=128
model_path="./artifacts/planckgpt-chat.pth"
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
print("\nType \"/help\" for more information\n")

HELP_TEXT = """Commands:
    /help   Show this list of commands
    /reset  Clear the conversation history so the model starts fresh
    /clear  Clear the console screen (the conversation history is kept)
    /stats  Toggle generation speed stats (tok/s) after each reply
    /exit   Quit the chat
"""

# Never treat what the user types as special tokens
encode = gpt.encoding.encode_ordinary

def build_prompt(history, message):
    """
    Render the conversation the same way finetune_mix.render does, but stopping
    at "Assistant:" so the model continues from there. Training rows are packed
    back to back, so every conversation but the first in a row is preceded by
    the previous one's end of text token: the leading EOS here reproduces that.
    """

    ids = [EOS]

    for past_message, past_reply in history:
        ids += encode(USER_PREFIX + past_message + ASSISTANT_PREFIX)
        ids += encode(" " + past_reply)
        ids.append(EOS)

    ids += encode(USER_PREFIX + message + ASSISTANT_PREFIX)

    return ids

def sample(logits, seen, temperature, topk, topp, penalty):
    """
    Sample the next token entirely on the GPU. Every shape is fixed and nothing
    is read back to the CPU, so this never waits on the GPU. Returns a [1] long
    tensor that is still on the GPU.
    """

    # Apply temperature scaling
    logits = logits / temperature

    # Penalize the tokens marked in seen (bool [vocab_size], built by the caller
    # from the recent window of this reply's own tokens)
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
history = []
# Whether to print generation speed after each reply, toggled with /stats
show_stats = False

while True:
    prompt = input("User: ")

    if not prompt.strip():
        continue
    if prompt == "/help":
        print(HELP_TEXT)
        continue
    if prompt == "/exit":
        break
    if prompt == "/reset":
        history = []
        print("(history cleared)\n")
        continue
    if prompt == "/clear":
        print("\033c", end="")
        continue
    if prompt == "/stats":
        show_stats = not show_stats
        print(f"(stats {'on' if show_stats else 'off'})\n")
        continue

    # Drop the oldest exchanges until there is room to answer
    current_tokens = build_prompt(history, prompt)

    while len(current_tokens) > context_window - max_length and len(history) > 0:
        history = history[1:]
        current_tokens = build_prompt(history, prompt)

    current_tokens = current_tokens[-(context_window - 1):]
    prompt_length = len(current_tokens)

    # Enable kv cache and reset previous kv caches
    gpt.kv_caches = []
    gpt.use_kv_cache = True

    print("Assistant:", end="")

    with torch.inference_mode():
        # Stack in case a char is made up of multiple tokens
        word_stack = []
        # The reply so far, and how much of it has already been printed
        reply = ""
        printed = 0

        # This reply's tokens, kept on the GPU so the repetition penalty mask can
        # be built there, and the mask itself, reused every step
        gen_buf = torch.empty(max_length, dtype=torch.long, device=gpt.device)
        num_generated = 0
        seen = torch.zeros(gpt.vocab_size, dtype=torch.bool, device=gpt.device)
        # Last sampled token as a [1] GPU tensor, set at the end of each step
        next_token = None

        # Speed tracking. The .item() call after sampling waits for the GPU, so
        # wall clock times taken after it are accurate without extra syncs
        start_time = time.perf_counter()
        first_token_time = None
        sampled = 0

        for i in range(max_length):
            if i == 0 or len(gpt.kv_caches) == 0:
                # First iteration: process full context
                input_tensor = torch.tensor(current_tokens[-context_window:], device=gpt.device).unsqueeze(0)
            else:
                # Subsequent: only process new token, reusing the sampled token
                # that is already on the GPU instead of copying it back over
                input_tensor = next_token.view(1, 1)

            # Forward pass
            with autocast(device_type=gpt.device.type, dtype=torch.bfloat16):
                output = gpt.forward(input_tensor, last_only=True)
            logits = output[0, -1, :]

            # Mark the recent window of this reply's tokens for the repetition
            # penalty. Only the reply's own tokens: the prompt is the user's
            # words, not the model's
            if repetition_penalty != 1.0:
                window_start = max(0, num_generated - repetition_window) if repetition_window > 0 else 0
                seen.zero_()
                seen[gen_buf[window_start:num_generated]] = True

            next_token = sample(logits, seen, temperature, topk, topp, repetition_penalty)

            # The one GPU to CPU sync per token: needed for the eos check,
            # printing, and the Python side token list
            next_token_id = next_token.item()

            # Count every sampled token (the final eos included) and note when
            # the first one arrived, which marks the end of prompt processing
            sampled += 1
            if first_token_time is None:
                first_token_time = time.perf_counter()

            # Stop on eos token, this is what the assistant turn was trained to end with
            if next_token_id == gpt.eos_token_id:
                break

            # Push newest token, on the CPU side and into the GPU buffer
            current_tokens.append(next_token_id)
            gen_buf[num_generated:num_generated + 1] = next_token
            num_generated += 1

            # Stream output
            word_stack.append(next_token_id)
            decoded_word = gpt.decode(word_stack)

            if "\ufffd" not in decoded_word:
                word_stack = []
                reply += decoded_word

                # Fallback stop: the model forgot the eos and started writing the
                # user's next turn instead. Cut the reply off there.
                if STOP_STRING in reply:
                    reply = reply.split(STOP_STRING)[0]
                    print(reply[printed:], end="", flush=True)
                    printed = len(reply)
                    break

                # Hold back a trailing partial stop string so it never reaches the
                # screen if the next token turns out to complete it
                limit = len(reply)
                for k in range(min(len(STOP_STRING) - 1, len(reply)), 0, -1):
                    if reply.endswith(STOP_STRING[:k]):
                        limit = len(reply) - k
                        break

                print(reply[printed:limit], end="", flush=True)
                printed = limit

            # Out of positions, stop rather than corrupt the rotary embeddings
            if len(current_tokens) >= context_window:
                break

        # Flush whatever was held back
        print(reply[printed:], end="", flush=True)

        end_time = time.perf_counter()

        # Print speed stats: prompt processing (time to first token) and the
        # token by token generation rate after it, which is the usual tok/s
        if show_stats and sampled > 0:
            ttft = first_token_time - start_time
            stats = f"[prompt: {prompt_length} tokens in {ttft * 1000:.0f} ms"

            if sampled > 1:
                decode_time = end_time - first_token_time
                stats += f" | generated: {sampled} tokens, {(sampled - 1) / decode_time:.1f} tok/s"
            else:
                stats += f" | generated: {sampled} token"

            print(f"\n\n{stats}]", end="")

    # Disable kv cache when done generating and clear kv cache
    gpt.use_kv_cache = False
    gpt.kv_caches = []

    history.append((prompt, reply.strip()))

    print("\n")
