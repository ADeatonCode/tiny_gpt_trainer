# trainer.py
# Teach the model to guess the next character, then save progress for later.
import copy
import hashlib
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import CharDataset, TinyGPT

# Run validation periodically and at epoch boundaries, without double-counting.

CPU_THREAD_LIMIT = 2

@torch.no_grad()
def evaluate(model, val_loader, vocab_size, device):
    """Return average cross-entropy loss on the validation set."""
    model.eval()
    total = 0.0
    count = 0
    for x, y in val_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        total += loss.item() * y.numel()
        count += y.numel()
    model.train()
    return total / max(1, count)


def load_training_text(data_path):
    paths = [p.strip() for p in data_path.split(";") if p.strip()]
    if not paths:
        raise ValueError("No training file selected.")
    chunks = []
    for fpath in paths:
        with open(fpath, "r", encoding="utf-8") as f:
            chunks.append(f.read())
    return chunks


def split_training_text(chunks, seq_len):
    # Keep each file split on its own so its ending stays in validation.
    train_chunks, val_chunks = [], []
    for text in chunks:
        val_size = len(text) // 10
        if val_size:
            train_chunks.append(text[:-val_size])
            val_chunks.append(text[-val_size:])
        else:
            train_chunks.append(text)
    train_text = "\n".join(train_chunks)
    val_text = "\n".join(val_chunks)
    if len(train_text) <= seq_len or len(val_text) <= seq_len:
        raise ValueError(
            "The selected text is too short for a 90/10 training/validation split "
            f"with sequence length {seq_len}. Use more text or a shorter sequence length."
        )
    return train_text, val_text


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def expand_checkpoint_model(model, state):
    """Keep existing character IDs while adding rows for new characters."""
    state = dict(state)
    for name in ("token_emb.weight", "head.weight", "head.bias"):
        old = state[name]
        current = model.state_dict()[name]
        if old.shape != current.shape:
            if old.shape[1:] != current.shape[1:] or old.shape[0] > current.shape[0]:
                raise ValueError(f"Saved parameter {name} has an incompatible shape.")
            expanded = current.clone()
            expanded[:old.shape[0]] = old
            state[name] = expanded
    model.load_state_dict(state)


def expand_optimizer_state(model, optimizer):
    for param in (model.token_emb.weight, model.head.weight, model.head.bias):
        for key, value in optimizer.state[param].items():
            if isinstance(value, torch.Tensor) and value.ndim and value.shape != param.shape:
                if value.shape[1:] != param.shape[1:] or value.shape[0] > param.shape[0]:
                    raise ValueError(f"Saved optimizer state {key} has an incompatible shape.")
                expanded = value.new_zeros(param.shape)
                expanded[:value.shape[0]] = value
                optimizer.state[param][key] = expanded


def fmt_duration(seconds):
    seconds = int(max(0, float(seconds or 0)))
    days = seconds // 86400
    hours = (seconds % 86400) // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{days}d {hours}h {minutes}m {secs}s"


def clock_text(text):
    if text is None:
        return fmt_duration(0)
    raw = str(text).strip()
    if not raw:
        return fmt_duration(0)
    if "d " in raw:
        return raw
    parts = raw.replace("h", " ").replace("m", " ").replace("s", " ").split()
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return raw
    hours, minutes, secs = (int(part) for part in parts)
    return fmt_duration(hours * 3600 + minutes * 60 + secs)


def pack_model(model, dataset, vocab_size, stopped=False, early_stopped=False):
    return {
        "model": model,
        "vocab_size": vocab_size,
        "stoi": dataset.stoi,
        "itos": dataset.itos,
        "chars": dataset.chars,
        "stopped": stopped,
        "early_stopped": early_stopped,
    }


def build_status(epoch, epochs, batch_idx, total_batches, total_loss,
                 epoch_history, secs_per_batch, epoch_eta_sec, overall_eta_sec,
                 val_loss=None):
    done = batch_idx + 1
    completed_lines = []
    for item in epoch_history:
        val_part = (
            f" | Val Loss: {float(item['val_loss']):.4f}"
            if item.get("val_loss") is not None else ""
        )
        completed_lines.append(
            f"Epoch {item['epoch']:2d}/{epochs} | "
            f"Batch {item['total_batches']}/{item['total_batches']} | "
            f"Loss: {item['loss']:.4f}{val_part} | {item['secs_per_batch']:.2f}s/batch | "
            f"Completed: {clock_text(item['time_str'])} | "
            f"Epoch ETA: {fmt_duration(0)} | "
            f"Overall ETA: {clock_text(item.get('overall_eta_str'))}"
        )
    return {
        "epoch": epoch + 1,
        "total_epochs": epochs,
        "batch": done,
        "total_batches": total_batches,
        "loss": total_loss / done,
        "val_loss": val_loss,
        "speed": secs_per_batch,
        "elapsed_str": "",
        "epoch_eta_str": fmt_duration(epoch_eta_sec),
        "overall_eta_str": fmt_duration(overall_eta_sec),
        "completed_lines": completed_lines,
    }


def train_model(data_path, d_model=64, batch_size=1024, seq_len=64, epochs=12,
                num_heads=4, num_layers=3, dropout=0.1, learning_rate=3e-4,
                max_seq=64, dim_feedforward=256,
                # --- new early-stopping controls ---------------------------------------------
                early_stopping=True, 
                val_every_batches=500, 
                val_patience=5, 
                val_min_delta=0.0001,
                # -----------------------------------------------------------------------------
                progress_callback=None, pause_callback=None, snapshot_callback=None,
                stop_callback=None, save_callback=None, resume=None):

    if seq_len < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("Sequence length, batch size, and epochs must be greater than 0.")
    chunks = load_training_text(data_path)
    train_text, val_text = split_training_text(chunks, seq_len)
    all_chars = set(train_text + val_text)
    if resume:
        stoi = dict(resume["stoi"])
        if sorted(stoi.values()) != list(range(len(stoi))):
            raise ValueError("The saved vocabulary has invalid character IDs.")
        new_chars = sorted(all_chars - stoi.keys())
        for ch in new_chars:
            stoi[ch] = len(stoi)
        if new_chars:
            print(f"[trainer] Added {len(new_chars)} missing character(s) to the saved vocabulary.")
    else:
        stoi = {ch: i for i, ch in enumerate(sorted(all_chars))}
    itos = {i: ch for ch, i in stoi.items()}
    chars = [itos[i] for i in range(len(itos))]
    train_dataset = CharDataset(train_text, seq_len=seq_len, stoi=stoi, itos=itos, chars=chars)
    val_dataset = CharDataset(val_text, seq_len=seq_len, stoi=stoi, itos=itos, chars=chars)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    signature = hashlib.sha256(
        repr((train_text, val_text, seq_len, chars)).encode("utf-8")
    ).hexdigest()

    total_batches = len(train_loader)
    vocab_size = len(train_dataset.chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and torch.get_num_threads() > CPU_THREAD_LIMIT:
        torch.set_num_threads(CPU_THREAD_LIMIT)
    if seq_len > max_seq:
        raise ValueError(f"seq_len ({seq_len}) cannot be larger than max_seq ({max_seq}).")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than 0.")
    # --- Early-stopping settings (new) ---
    early_stopping = bool(early_stopping)
    val_every_batches = max(1, int(val_every_batches))
    val_patience = max(1, int(val_patience))
    val_min_delta = max(0.0, float(val_min_delta))
    #--------------------------------------
    model = TinyGPT(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        max_seq=max_seq,
        dropout=dropout,
        dim_feedforward=dim_feedforward,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.05,)

    start_epoch = 0
    epoch_history = []
    batch_count = 0
    avg_batch_sec = 0.0
    last_val_loss = None
    best_val_loss = None
    best_model_state = None
    best_optimizer_state = None
    patience_reference = None
    val_climb_count = 0

    if resume:
        # Reuse saved character IDs so old model weights keep their meaning.
        expand_checkpoint_model(model, resume["model_state"])
        optimizer.load_state_dict(resume["optimizer_state"])
        # Move optimizer state tensors to the device
        for state in optimizer.state.values():
            for key, val in state.items():
                if isinstance(val, torch.Tensor):
                    state[key] = val.to(device)
        expand_optimizer_state(model, optimizer)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        start_epoch = int(resume.get("next_epoch") or 0)
        epoch_history = list(resume.get("epoch_history") or [])
        batch_count = int(resume.get("batch_count") or 0)
        avg_batch_sec = float(resume.get("avg_batch_sec") or 0.0)
        if resume.get("validation_signature") == signature and resume.get("best_model_state") is not None:
            best_val_loss = float(resume["best_val_loss"])
            best_model_state = resume["best_model_state"]
            best_optimizer_state = resume["best_optimizer_state"]
            # Disabled early stopping can leave this value blank in a save.
            saved_patience_reference = resume.get("patience_reference")
            patience_reference = (
                best_val_loss
                if saved_patience_reference is None
                else float(saved_patience_reference)
            )
            val_climb_count = int(resume.get("val_climb_count") or 0)
        else:
            print("[trainer] Validation data or vocabulary changed; measuring a new baseline.")
        print(f"[trainer] Continuing from epoch {start_epoch + 1}.")

    print(f"[trainer] Starting training on {device} for {epochs} epochs...")

    def note_batch(batch_sec):
        nonlocal batch_count, avg_batch_sec
        batch_count += 1
        avg_batch_sec += (batch_sec - avg_batch_sec) / batch_count

    def emit_progress(batch_idx, total_loss):
        if not progress_callback:
            return
        remaining_this = total_batches - (batch_idx + 1)
        remaining_epochs = epochs - (epoch + 1)
        epoch_eta = avg_batch_sec * remaining_this
        overall_eta = avg_batch_sec * (remaining_this + total_batches * remaining_epochs)
        progress_callback(build_status(
            epoch, epochs, batch_idx, total_batches, total_loss,
            epoch_history, avg_batch_sec, epoch_eta, overall_eta,
            val_loss=last_val_loss,
        ))

    def save_progress(next_epoch, finished):
        if not save_callback:
            return
        save_callback({
            "model": model,
            "optimizer": optimizer,
            "dataset": train_dataset,
            "epoch_history": list(epoch_history),
            "next_epoch": next_epoch,
            "finished": finished,
            "batch_count": batch_count,
            "avg_batch_sec": avg_batch_sec,
            "validation_signature": signature,
            "best_val_loss": best_val_loss,
            "best_model_state": best_model_state,
            "best_optimizer_state": best_optimizer_state,
            "patience_reference": patience_reference,
            "val_climb_count": val_climb_count,
        })

    def check_val_stop(val_loss):
        """Track the exact best model and patience for meaningful improvements."""
        nonlocal best_val_loss, best_model_state, best_optimizer_state
        nonlocal patience_reference, val_climb_count

        # Always track the best model, even if early stopping is turned off
        if not math.isfinite(val_loss):
            raise ValueError("Validation loss is not finite; training cannot safely continue.")

        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = cpu_copy(model.state_dict())
            best_optimizer_state = cpu_copy(optimizer.state_dict())

        # If early stopping is disabled, never stop
        if not early_stopping:
            return False

        # Normal early-stopping logic
        if patience_reference is None or val_loss < patience_reference - val_min_delta:
            patience_reference = val_loss
            val_climb_count = 0
            return False

        val_climb_count += 1
        print(
            f"[trainer] No significant validation improvement (loss {val_loss:.4f}, best {best_val_loss:.4f}) "
            f"[{val_climb_count}/{val_patience}]"
            )
        return val_climb_count >= val_patience

    def restore_best_weights():
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            optimizer.load_state_dict(best_optimizer_state)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            print(f"[trainer] Restored best weights (Val loss: {best_val_loss:.4f}).")

    if best_val_loss is None:
        last_val_loss = evaluate(model, val_loader, vocab_size, device)
        check_val_stop(last_val_loss)
        print(f"[trainer] Initial validation loss: {last_val_loss:.4f}")
    else:
        last_val_loss = None
    # A user-requested continuation gets a fresh patience window.
    if resume and resume.get("finished"):
        val_climb_count = 0
        patience_reference = best_val_loss

    if not resume:
        save_progress(0, finished=False)

    for epoch in range(start_epoch, epochs):
        epoch_start = time.monotonic()
        total_loss = 0.0

        for batch_idx, (x, y) in enumerate(train_loader):
            batch_started = time.monotonic()
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = nn.functional.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            if not torch.isfinite(loss):
                raise ValueError("Training loss is not finite; training cannot safely continue.")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            # Mid-epoch validation
            if (batch_idx + 1) % val_every_batches == 0:
                last_val_loss = evaluate(model, val_loader, vocab_size, device)
                print(
                    f"  [mid-epoch] batch {batch_idx+1} | "
                    f"train loss so far {total_loss/(batch_idx+1):.4f} | val loss {last_val_loss:.4f}"
                )
                if check_val_stop(last_val_loss):
                    print(f"[trainer] Early stopping at epoch {epoch+1}, batch {batch_idx+1}.")
                    restore_best_weights()
                    last_val_loss = best_val_loss
                    emit_progress(batch_idx, total_loss)
                    save_progress(epoch, finished=True)
                    return pack_model(model, train_dataset, vocab_size, early_stopped=True)
                save_progress(epoch, finished=False)

            if stop_callback and stop_callback():
                print("[trainer] Training stopped.")
                save_progress(epoch, finished=False)
                return pack_model(model, train_dataset, vocab_size, stopped=True)

            paused_for = 0.0
            if pause_callback and pause_callback():
                if snapshot_callback:
                    snapshot_callback(pack_model(model, train_dataset, vocab_size))
                pause_started = time.monotonic()
                while pause_callback():
                    if stop_callback and stop_callback():
                        print("[trainer] Training stopped.")
                        save_progress(epoch, finished=False)
                        return pack_model(model, train_dataset, vocab_size, stopped=True)
                    time.sleep(0.05)
                paused_for = time.monotonic() - pause_started
                epoch_start += paused_for
                model.train()
                if stop_callback and stop_callback():
                    print("[trainer] Training stopped.")
                    save_progress(epoch, finished=False)
                    return pack_model(model, train_dataset, vocab_size, stopped=True)

            batch_sec = max(0.0, time.monotonic() - batch_started - paused_for)
            note_batch(batch_sec)
            emit_progress(batch_idx, total_loss)

        # End of epoch validation
        avg_loss = total_loss / total_batches
        if total_batches % val_every_batches:
            last_val_loss = evaluate(model, val_loader, vocab_size, device)
            print(
                f"[trainer] Epoch {epoch+1}/{epochs} | "
                f"Train loss: {avg_loss:.4f} | Val loss: {last_val_loss:.4f}"
            )
            should_stop = check_val_stop(last_val_loss)
        else:
            should_stop = False

        epoch_time = time.monotonic() - epoch_start
        remaining_epochs = epochs - (epoch + 1)
        epoch_history.append({
            "epoch": epoch + 1,
            "total_batches": total_batches,
            "loss": avg_loss,
            "val_loss": last_val_loss,
            "secs_per_batch": avg_batch_sec,
            "epoch_time": epoch_time,
            "time_str": fmt_duration(epoch_time),
            "overall_eta_str": fmt_duration(avg_batch_sec * total_batches * remaining_epochs),
        })

        next_epoch = epoch + 1
        if should_stop:
            print(f"[trainer] Early stopping after epoch {epoch+1}.")
            restore_best_weights()
            last_val_loss = best_val_loss
            save_progress(next_epoch, finished=True)
            emit_progress(total_batches - 1, total_loss)
            return pack_model(model, train_dataset, vocab_size, early_stopped=True)

        if next_epoch >= epochs:
            restore_best_weights()
            last_val_loss = best_val_loss
        save_progress(next_epoch, finished=next_epoch >= epochs)
        emit_progress(total_batches - 1, total_loss)

    print("[trainer] Training finished.")
    return pack_model(model, train_dataset, vocab_size)