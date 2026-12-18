# generation.py
# This file asks a trained model to write new letters.
# The trainer process calls it when someone presses Generate.
# It does not teach the model. It only uses what the model already learned.

import torch


def generate_text(model_data, prompt, max_new_tokens=100, temperature=0.85, top_k=40, prefix=""):
    """
    Generate text using a trained TinyGPT model.

    The lesson only taught the last seat of a full window (max_seq letters).
    A short prompt is placed in that seat. prefix, when we have it, is real
    lesson text sitting to the left. The caller still sees only the prompt
    plus the new letters.
    """
    if model_data is None:
        return "Error: No trained model provided."
    if not prompt:
        return "Error: Type a prompt first."

    model = model_data["model"]
    stoi = model_data["stoi"]
    itos = model_data["itos"]

    model.eval()
    device = next(model.parameters()).device
    max_seq = getattr(model, "max_seq", 64) or 64

    missing = next((ch for ch in prompt if ch not in stoi), None)
    if missing is not None:
        return f"Error: Character '{missing}' not in vocabulary."

    # Unknown letters in the left-hand text are skipped. They must not fail the test.
    prefix_ids = [stoi[ch] for ch in prefix if ch in stoi]
    prompt_ids = [stoi[ch] for ch in prompt]
    ids = prefix_ids + prompt_ids
    if len(ids) >= max_seq:
        ids = ids[-max_seq:]
    else:
        pad = stoi[" "] if " " in stoi else prompt_ids[0]
        ids = [pad] * (max_seq - len(ids)) + ids

    idx = torch.tensor([ids], dtype=torch.long, device=device)
    new_chars = []
    heat = temperature if temperature and temperature > 0 else 1.0
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(idx[:, -max_seq:]).float() / heat
            choices = logits.size(-1)
            if top_k and 0 < top_k < choices:
                cutoff = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        new_chars.append(itos[int(next_token.item())])
        # Keep the window full so the next guess still uses the trained seat.
        idx = torch.cat([idx[:, -(max_seq - 1):], next_token], dim=1)

    return prompt + "".join(new_chars)


# ====================== Quick Test ======================
if __name__ == "__main__":
    print("Generation module loaded successfully.")
