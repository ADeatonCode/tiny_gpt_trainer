# server.py
# This is the trainer process.
# It learns even when the window is closed.
# The window on this computer and the phone page both talk to this file.
# They do not do the learning themselves.

import json
import os
import random
import re
import signal
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from checkpoint import checkpoint_matches, load_checkpoint, save_checkpoint
from generation import generate_text
from service_config import CHECKPOINT_NAME, PORT
from trainer import clock_text, fmt_duration, load_training_text, split_training_text, train_model
from utils import TinyGPT
from web_page import page_html

# The folder this program lives in.
HERE = os.path.dirname(os.path.abspath(__file__))
# The full path of the save file.
CHECKPOINT_PATH = os.path.join(HERE, CHECKPOINT_NAME)

# The start screen only lists text files in this folder.
TEXT_FOLDERS = [
    os.path.normpath(os.path.join(HERE, "..", "texts")),
]

# Filled in when the process opens the home-network door.
# The window reads this so a person can tell a phone which address to open.
PAGE_URL = ""

# These are the knobs the window can set.
PARAM_TYPES = {
    "d_model": int,
    "num_heads": int,
    "num_layers": int,
    "dropout": float,
    "learning_rate": float,
    "dim_feedforward": int,
    "batch_size": int,
    "seq_len": int,
    "max_seq": int,
    "epochs": int,
     # New early-stopping controls
    "early_stopping": bool,
    "val_every_batches": int,
    "val_patience": int,
    "val_min_delta": float,
}


class TrainerService:
    """One trainer. Many screens can ask it questions.

    Only one lesson runs at a time.
    """

    def __init__(self):
        # The lock stops two requests from changing things at the same instant.
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        # The learning happens on this thread, not on the screen.
        self.thread = None
        # The live model, kept in memory so a test can use it.
        self.model_pack = None
        self.tests = []
        self.files = []
        self.params = {}
        # Clock pieces. We add them up so a pause does not count as study time.
        self.elapsed_base = 0.0
        self.segment_start = None
        self.status = self._empty_status()
        # If a save file is already here, remember that we can continue.
        saved = load_checkpoint(CHECKPOINT_PATH)
        if saved:
            self.status["has_checkpoint"] = True
            self.files = list(saved.get("files") or [])
            self.params = dict(saved.get("config") or {})
            self.elapsed_base = float(saved.get("elapsed_sec") or 0.0)
            self._remember_model(saved)
            if saved.get("finished"):
                self._show_finished_lesson(saved)
            else:
                self.status["message"] = "A saved model is ready. You can continue training."
        self._load_saved_tests()

    def _empty_status(self):
        """The progress sheet we show when nothing is happening."""
        return {
            "running": False,
            "paused": False,
            "phase": "idle",
            "epoch": 0,
            "total_epochs": 0,
            "batch": 0,
            "total_batches": 0,
            "loss": 0.0,
            "val_loss": None,
            "speed": 0.0,
            "elapsed_str": "0d 0h 0m 0s",
            "epoch_eta_str": "0d 0h 0m 0s",
            "overall_eta_str": "0d 0h 0m 0s",
            "completed_lines": [],
            "message": "",
            "files": [],
            "params": {},
            "tests": [],
            "has_checkpoint": False,
            "error": "",
        }

    def _elapsed_now(self):
        """How long the model has been learning, not counting pauses."""
        extra = 0.0
        if self.segment_start is not None:
            extra = time_monotonic() - self.segment_start
        return self.elapsed_base + extra

    def _show_finished_lesson(self, saved):
        """Put a completed lesson on the progress sheet.

        The phase stays finished until someone clicks. A new process would
        otherwise open as idle and hide the fact that the lesson just ended.
        """
        config = saved.get("config") or {}
        history = list(saved.get("epoch_history") or [])
        epochs = int(config.get("epochs") or 0)
        lines = []
        for item in history:
            val_part = (
                f" | Val Loss: {float(item['val_loss']):.4f}"
                if item.get("val_loss") is not None else ""
            )
            lines.append(
                f"Epoch {int(item['epoch']):2d}/{epochs} | "
                f"Batch {item['total_batches']}/{item['total_batches']} | "
                f"Loss: {float(item['loss']):.4f}{val_part} | {float(item['secs_per_batch']):.2f}s/batch | "
                f"Completed: {clock_text(item['time_str'])} | "
                f"Epoch ETA: {fmt_duration(0)} | "
                f"Overall ETA: {clock_text(item.get('overall_eta_str'))}"
            )
        last = history[-1] if history else {}
        self.status["phase"] = "finished"
        self.status["message"] = "Training finished. The model was saved."
        self.status["epoch"] = int(saved.get("next_epoch", epochs))
        self.status["total_epochs"] = epochs
        self.status["loss"] = float(last.get("loss") or 0.0)
        self.status["val_loss"] = saved.get("best_val_loss", last.get("val_loss"))
        self.status["batch"] = int(last.get("total_batches") or 0)
        self.status["total_batches"] = int(last.get("total_batches") or 0)
        self.status["speed"] = float(last.get("secs_per_batch") or 0.0)
        self.status["completed_lines"] = lines
        self.status["files"] = list(self.files)
        self.status["params"] = dict(self.params)

    def note_user_action(self):
        """A click after the lesson ends means the trainer is waiting again.

        Starting a new lesson does its own phase change after this.
        The automatic progress refresh is not a click, so it does not call this.
        """
        with self.lock:
            if self.status.get("phase") == "finished" and not self.status.get("running"):
                self.status["phase"] = "idle"

    def snapshot(self):
        """A copy of the progress sheet that is safe to send out."""
        with self.lock:
            picture = dict(self.status)
            picture["elapsed_str"] = fmt_duration(self._elapsed_now())
            picture["files"] = list(self.files)
            picture["params"] = dict(self.params)
            picture["tests"] = list(self.tests)
            picture["page_url"] = PAGE_URL
            return picture

    def _remember_model(self, saved):
        """Build a model from a save file so we can test before training more."""
        config = saved.get("config") or {}
        try:
            model = TinyGPT(
                vocab_size=saved["vocab_size"],
                d_model=config["d_model"],
                num_heads=config["num_heads"],
                num_layers=config["num_layers"],
                max_seq=config["max_seq"],
                dropout=config["dropout"],
                dim_feedforward=config["dim_feedforward"],
            )
            model.load_state_dict(saved["model_state"])
            self.model_pack = {
                "model": model,
                "stoi": saved["stoi"],
                "itos": saved["itos"],
                "chars": saved.get("chars"),
                "vocab_size": saved["vocab_size"],
            }
        except Exception as error:
            # A broken save file should not stop the process from starting.
            self.status["message"] = f"Could not open the save file. {error}"

    def _config_from_params(self, params):
        """Pull just the model-size knobs out of the settings."""
        keys = (
            "d_model", "num_heads", "num_layers", "dropout",
            "learning_rate", "dim_feedforward", "batch_size",
            "seq_len", "max_seq", "epochs",
            # New early_stopping controls
             "early_stopping", "val_every_batches", "val_patience", "val_min_delta",
        )
        return {key: params[key] for key in keys}

    def _matrix_changed(self, saved, shape):
        """True when the saved weights cannot fit the settings just chosen."""
        saved_config = saved.get("config") or {}
        return any(saved_config.get(key) != value for key, value in shape.items())

    def _lesson_risk(self, saved):
        """finished or near. A near lesson is in its last stretch."""
        if not saved:
            return ""
        config = saved.get("config") or {}
        try:
            epochs = int(config.get("epochs") or 0)
            done = int(saved.get("next_epoch") or 0)
        except (TypeError, ValueError):
            return ""
        if saved.get("finished") or (epochs and done >= epochs):
            return "finished"
        if epochs and (done >= max(1, epochs - 1) or done / epochs >= 0.75):
            return "near"
        return ""

    def import_checkpoint(self, data, confirm_replace=False, confirm_text=""):
        """Replace the live training with a file the user exported earlier."""
        if not data:
            raise RuntimeError("Choose a training file to import.")
        import io
        import torch
        try:
            incoming = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        except Exception as error:
            raise RuntimeError(f"That file is not a training save. {error}")
        if not isinstance(incoming, dict) or "model_state" not in incoming:
            raise RuntimeError("That file is not a training save.")
        config = incoming.get("config") or {}
        needed = ("d_model", "num_heads", "num_layers", "max_seq", "dropout", "dim_feedforward")
        if any(key not in config for key in needed):
            raise RuntimeError("That file is not a training save.")
        # Build the model first. A bad file must not replace the live one.
        try:
            model = TinyGPT(
                vocab_size=incoming["vocab_size"],
                d_model=config["d_model"],
                num_heads=config["num_heads"],
                num_layers=config["num_layers"],
                max_seq=config["max_seq"],
                dropout=config["dropout"],
                dim_feedforward=config["dim_feedforward"],
            )
            model.load_state_dict(incoming["model_state"])
        except Exception as error:
            raise RuntimeError(f"That file is not a training save. {error}")
        pack = {
            "model": model,
            "stoi": incoming.get("stoi"),
            "itos": incoming.get("itos"),
            "chars": incoming.get("chars"),
            "vocab_size": incoming.get("vocab_size"),
        }
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("Training is running. Stop it before importing.")
            on_disk = load_checkpoint(CHECKPOINT_PATH)
            risk = self._lesson_risk(on_disk)
            if on_disk and risk in ("finished", "near"):
                typed = str(confirm_text or "").strip().upper()
                if not confirm_replace or typed != "YES":
                    raise RuntimeError(
                        "This model is finished or nearly finished. "
                        "Type YES to replace it with the imported training."
                    )
            folder = os.path.dirname(CHECKPOINT_PATH)
            if folder:
                os.makedirs(folder, exist_ok=True)
            temp_path = CHECKPOINT_PATH + ".import"
            with open(temp_path, "wb") as handle:
                handle.write(data)
            os.replace(temp_path, CHECKPOINT_PATH)
            self.model_pack = pack
            self.files = list(incoming.get("files") or [])
            self.params = dict(config)
            self.elapsed_base = float(incoming.get("elapsed_sec") or 0.0)
            self.segment_start = None
            self.tests = []
            self._write_tests()
            self.status = self._empty_status()
            self.status["has_checkpoint"] = True
            self.status["tests"] = []
            if incoming.get("finished"):
                self._show_finished_lesson(incoming)
            else:
                history = list(incoming.get("epoch_history") or [])
                last = history[-1] if history else {}
                self.status["phase"] = "idle"
                self.status["message"] = "Imported a saved model. You can continue training."
                self.status["epoch"] = int(incoming.get("next_epoch") or 0)
                self.status["total_epochs"] = int(config.get("epochs") or 0)
                self.status["loss"] = float(last.get("loss") or 0.0)
                self.status["val_loss"] = last.get("val_loss")
                self.status["files"] = list(self.files)
                self.status["params"] = dict(self.params)
            message = self.status.get("message") or "Imported the training file."
        return {"ok": True, "message": message}

    def _discard_checkpoint(self):
        """Remove the old weights so the next save can write a new matrix."""
        self.model_pack = None
        for path in (CHECKPOINT_PATH, CHECKPOINT_PATH + ".tmp"):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError as error:
                raise RuntimeError(f"Could not replace the saved model. {error}")

    def start(self, files, params, fresh=False, confirm_replace=False, confirm_text=""):
        """Begin a lesson, or continue one if a matching save file exists."""
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("Training is already running.")
            clean_files = [path.strip() for path in files if path and path.strip()]
            if not clean_files:
                raise RuntimeError("Pick at least one text file.")
            typed = {}
            for name in PARAM_TYPES:
                raw = params.get(name)
                converter = PARAM_TYPES[name]
                if converter is bool:
                    # Accept 1/0, "1"/"0", true/false, yes/no
                    typed[name] = str(raw).strip().lower() in ("1", "true", "yes", "on")
                else:
                    typed[name] = converter(raw)
            # The model shape has to match the save file.
            # Epoch count and learning speed are allowed to change.
            shape_keys = (
                "d_model", "num_heads", "num_layers", "dropout",
                "dim_feedforward", "max_seq",
            )
            shape = {key: typed[key] for key in shape_keys}
            on_disk = load_checkpoint(CHECKPOINT_PATH)
            saved = None if fresh else on_disk
            replaced = False
            will_replace = bool(on_disk) and (
                fresh or self._matrix_changed(on_disk, shape)
            )
            # Confirm before throwing away an existing checkpoint.
            if will_replace:
                if not confirm_replace:
                    raise RuntimeError(
                        "Parameters have changed. Confirm before the old training is replaced."
                    )
                self._discard_checkpoint()
                saved = None
                replaced = True
            elif saved and not checkpoint_matches(saved, clean_files, shape):
                raise RuntimeError(
                    "A saved model exists for different files or settings. "
                    "Use Start Over to train a new one."
                )
            # Start Training with a new matrix must not load the old weights.
            # Drop the save file and let this lesson write a fresh one.
            if saved and self._matrix_changed(saved, shape):
                if not confirm_replace:
                    raise RuntimeError(
                        "Parameters have changed. Confirm before the old training is replaced."
                    )
                self._discard_checkpoint()
                saved = None
                replaced = True
            elif saved and not checkpoint_matches(saved, clean_files, shape):
                raise RuntimeError(
                    "A saved model exists for different files or settings. "
                    "Use Start Over to train a new one."
                )
            if saved and int(saved.get("next_epoch") or 0) >= typed["epochs"]:
                raise RuntimeError(
                    "This model already finished its epochs. Test it, or use Start Over."
                )

            self.files = clean_files
            self.params = typed
            self.stop_event.clear()
            self.pause_event.clear()
            self.status.update(self._empty_status())
            self.status["running"] = True
            self.status["phase"] = "training"
            self.status["message"] = (
                "New settings replaced the saved model. Training is starting..."
                if replaced else "Training is starting..."
            )
            self.status["files"] = list(clean_files)
            self.status["params"] = dict(typed)
            self.status["total_epochs"] = typed["epochs"]
            self.status["has_checkpoint"] = saved is not None
            if saved:
                self.elapsed_base = float(saved.get("elapsed_sec") or 0.0)
            else:
                self.elapsed_base = 0.0
            self.segment_start = time_monotonic()

        # The lesson runs beside the web door, not inside it.
        self.thread = threading.Thread(
            target=self._train,
            args=(clean_files, typed, saved),
            daemon=True,
        )
        self.thread.start()
        return {"ok": True}

    def restart(self):
        """Open the save file and keep learning."""
        saved = load_checkpoint(CHECKPOINT_PATH)
        if not saved:
            raise RuntimeError("There is no saved model to continue.")
        return self.start(saved.get("files") or [], saved.get("config") or {}, fresh=False)

    def stop(self):
        """Ask the lesson to stop. It saves before it quits."""
        self.stop_event.set()
        # If we were paused, the loop is waiting. Let it wake up and save.
        self.pause_event.clear()
        with self.lock:
            if self.status["running"]:
                self.status["message"] = "Stopping and saving..."
        return {"ok": True}

    def pause(self):
        """Pause after the current batch so someone can test the model."""
        with self.lock:
            if not self.status["running"]:
                raise RuntimeError("Training is not running.")
            # Bank the study time so the pause does not get counted.
            if self.segment_start is not None:
                self.elapsed_base += time_monotonic() - self.segment_start
                self.segment_start = None
        self.pause_event.set()
        with self.lock:
            self.status["message"] = "Pausing after the current batch..."
        return {"ok": True}

    def resume(self):
        """Continue after a pause, or continue from the saved checkpoint if stopped."""
        with self.lock:
            running = self.status["running"]
        if not running:
            return self.restart()
        self.pause_event.clear()
        with self.lock:
            if self.status["running"]:
                self.segment_start = time_monotonic()
                self.status["paused"] = False
                self.status["phase"] = "training"
                self.status["message"] = "Resuming training..."
        return {"ok": True}

    def random_prompt(self):
        """Pick a short phrase from the training portion of the selected texts."""
        with self.lock:
            files = list(self.files)
            seq_len = int(self.params.get("seq_len") or 64)
        if not files:
            raise RuntimeError("Select training text before choosing a random prompt.")
        text, _ = split_training_text(load_training_text(";".join(files)), seq_len)
        offset = random.randrange(len(text))
        if offset and not text[offset - 1].isspace():
            end = re.search(r"\s", text[offset:])
            offset = offset + end.end() if end else 0
        match = re.search(r"\S+", text[offset:])
        if not match:
            match = re.search(r"\S+", text)
            offset = 0
        if not match:
            raise RuntimeError("The training text has no words to use as a prompt.")
        start = offset + match.start()
        limit = min(seq_len, 48)
        phrase = text[start:start + limit].splitlines()[0].strip()
        if start + len(phrase) < len(text) and not text[start + len(phrase)].isspace():
            boundary = max(phrase.rfind(" "), phrase.rfind("\t"))
            if boundary > 0:
                phrase = phrase[:boundary]
        return {"prompt": phrase}

    def test(self, prompt, max_new_tokens=80):
        """Write new text from a prompt, using the newest weights."""
        paused_for_test = False
        try:
            with self.lock:
                running = self.status["running"]
                already_paused = self.pause_event.is_set()
            if running and not already_paused:
                self.pause()
                paused_for_test = True
                self._wait_until_ready()

            with self.lock:
                pack = self.model_pack
            if not pack:
                # No live model yet. Try the save file.
                saved = load_checkpoint(CHECKPOINT_PATH)
                if saved:
                    self._remember_model(saved)
                with self.lock:
                    pack = self.model_pack
            if not pack:
                raise RuntimeError("No trained model yet.")

            result = generate_text(
                pack,
                prompt,
                max_new_tokens=max_new_tokens,
                prefix=self._prompt_prefix(prompt, pack),
            )
            with self.lock:
                # The loss on the progress sheet at the moment of this test.
                loss = round(float(self.status.get("loss") or 0.0), 4)
                self.tests.append({"prompt": prompt, "result": result, "loss": loss})
                self.tests = self.tests[-20:]
                self.status["tests"] = list(self.tests)
                self._write_tests()
            return {"ok": True, "result": result}
        finally:
            # A failed test must not leave the lesson parked.
            if paused_for_test:
                self.resume()

    def _load_saved_tests(self):
        """Open the history file that sits beside the live training file."""
        path = tests_sidecar(CHECKPOINT_PATH)
        if not os.path.isfile(path):
            return
        try:
            self.tests = read_tests_file(path)
        except Exception:
            self.tests = []
        self.status["tests"] = list(self.tests)

    def _write_tests(self):
        """Save the test list beside the live training file."""
        path = tests_sidecar(CHECKPOINT_PATH)
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        temp = path + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump({"tests": list(self.tests)}, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp, path)

    def replace_tests(self, items):
        """Replace the test list, usually from a file imported with a .pt."""
        clean = clean_tests(items)
        with self.lock:
            self.tests = clean
            self.status["tests"] = list(self.tests)
            self._write_tests()
        return {"ok": True, "count": len(self.tests), "message": "Loaded the test history."}

    def _prompt_prefix(self, prompt, pack):
        """Lesson text that sits to the left of a short prompt.

        The model answers from the last seat of a full window.
        Real letters from the lesson fill the seats in front of the prompt.
        """
        max_seq = getattr(pack["model"], "max_seq", 64) or 64
        need = max_seq - len(prompt or "")
        if need <= 0:
            return ""
        with self.lock:
            paths = list(self.files)
        for path in paths:
            try:
                with open(path, encoding="utf-8") as handle:
                    text = handle.read()
            except OSError:
                continue
            spot = text.rfind(prompt) if prompt else -1
            if spot > 0:
                return text[max(0, spot - need):spot]
            return text[:need]
        return ""

    def _wait_until_ready(self):
        """Wait until the training loop has parked and handed over the model."""
        # A batch is a few seconds. A save at the end of an epoch can be longer.
        # 20 seconds was short enough to give up and leave the lesson parked.
        for _ in range(2400):
            with self.lock:
                ready = self.model_pack is not None and self.status.get("paused")
                running = self.status["running"]
            if ready or not running:
                return
            threading.Event().wait(0.05)
        raise RuntimeError("The model was not ready to test.")

    def _on_progress(self, status):
        """The training loop calls this after each batch."""
        with self.lock:
            self.status.update(status)
            self.status["running"] = True
            self.status["phase"] = "paused" if self.pause_event.is_set() else "training"
            self.status["elapsed_str"] = fmt_duration(self._elapsed_now())
            self.status["files"] = list(self.files)
            self.status["params"] = dict(self.params)
            self.status["tests"] = list(self.tests)
            self.status["has_checkpoint"] = os.path.exists(CHECKPOINT_PATH)
            self.status["message"] = ""

    def _on_save(self, info):
        """Write a checkpoint. Called at the end of an epoch and on stop."""
        # Freeze the clock number into the file so the next day can add to it.
        elapsed = self._elapsed_now()
        self.elapsed_base = elapsed
        self.segment_start = time_monotonic()
        config = self._config_from_params(self.params)
        payload = {
            "version": 1,
            "model_state": info["model"].state_dict(),
            "optimizer_state": info["optimizer"].state_dict(),
            "config": config,
            "files": list(self.files),
            "stoi": info["dataset"].stoi,
            "itos": info["dataset"].itos,
            "chars": info["dataset"].chars,
            "vocab_size": len(info["dataset"].chars),
            "next_epoch": info["next_epoch"],
            "epoch_history": info["epoch_history"],
            "batch_count": info["batch_count"],
            "avg_batch_sec": info["avg_batch_sec"],
            "elapsed_sec": elapsed,
            "finished": info["finished"],
            "validation_signature": info["validation_signature"],
            "best_val_loss": info["best_val_loss"],
            "best_model_state": info["best_model_state"],
            "best_optimizer_state": info["best_optimizer_state"],
            "patience_reference": info["patience_reference"],
            "val_climb_count": info["val_climb_count"],
        }
        save_checkpoint(CHECKPOINT_PATH, payload)
        # Keep a live copy so a test still works after the save.
        self.model_pack = {
            "model": info["model"],
            "stoi": info["dataset"].stoi,
            "itos": info["dataset"].itos,
            "chars": info["dataset"].chars,
            "vocab_size": len(info["dataset"].chars),
        }
        with self.lock:
            self.status["has_checkpoint"] = True
            self.status["message"] = "Saved the model."
        print(f"[server] Saved checkpoint at epoch {info['next_epoch']}.")

    def _train(self, files, params, saved):
        """Run one lesson from start to finish, or until someone presses stop."""
        try:
            result = train_model(
                data_path=";".join(files),
                d_model=params["d_model"],
                num_heads=params["num_heads"],
                num_layers=params["num_layers"],
                dropout=params["dropout"],
                learning_rate=params["learning_rate"],
                dim_feedforward=params["dim_feedforward"],
                batch_size=params["batch_size"],
                seq_len=params["seq_len"],
                max_seq=params["max_seq"],
                epochs=params["epochs"],
                # New early-stopping controls
                early_stopping=params.get("early_stopping", True),
                val_every_batches=params.get("val_every_batches", 500),
                val_patience=params.get("val_patience", 5),
                val_min_delta=params.get("val_min_delta", 0.0001),
                resume=saved,
                progress_callback=self._on_progress,
                pause_callback=self.pause_event.is_set,
                snapshot_callback=self._mark_paused,
                stop_callback=self.stop_event.is_set,
                save_callback=self._on_save,
            )
            with self.lock:
                self.model_pack = result
                self.status["running"] = False
                self.status["paused"] = False
                if result.get("stopped"):
                    self.status["phase"] = "idle"
                    self.status["message"] = "Training stopped. The model was saved."
                elif result.get("early_stopped"):
                    self.status["phase"] = "finished"
                    self.status["message"] = "Early stopping: the best validation model was saved."
                else:
                    self.status["phase"] = "finished"
                    self.status["message"] = "Training finished. The model was saved."
        except Exception as error:
            with self.lock:
                self.status["running"] = False
                self.status["paused"] = False
                self.status["phase"] = "error"
                self.status["error"] = str(error)
                self.status["message"] = str(error)
            print(f"[server] Training error: {error}")
        finally:
            self.segment_start = None

    def _mark_paused(self, pack):
        """The loop calls this once it is safe to test the model."""
        with self.lock:
            self.model_pack = pack
            self.status["paused"] = True
            self.status["phase"] = "paused"
            self.status["message"] = "Paused for testing."



def tests_sidecar(pt_path):
    """The history file that belongs beside a training file."""
    root, _ext = os.path.splitext(pt_path)
    return root + ".tests.json"


def clean_tests(items):
    """Keep the prompt, the answer, and the loss tag. The last 20 stay."""
    clean = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        record = {
            "prompt": str(item.get("prompt") or ""),
            "result": str(item.get("result") or ""),
        }
        if item.get("loss") is not None and item.get("loss") != "":
            record["loss"] = round(float(item["loss"]), 4)
        clean.append(record)
    return clean[-20:]


def read_tests_file(path):
    """Read a history file saved next to a training file."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        items = payload.get("tests") or []
    elif isinstance(payload, list):
        items = payload
    else:
        raise RuntimeError("That file is not a test history.")
    return clean_tests(items)


def time_monotonic():
    """A clock that only moves forward. Used to measure study time."""
    import time
    return time.monotonic()


# One shared trainer for every connection.
SERVICE = TrainerService()


def list_training_texts():
    """The text files a phone is allowed to choose.

    Each item has a short name and the full path on this computer.
    """
    found = []
    seen = set()
    for folder in TEXT_FOLDERS:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            # Only plain text. Skip save files and pictures.
            if not name.lower().endswith(".txt"):
                continue
            path = os.path.join(folder, name)
            if not os.path.isfile(path) or path in seen:
                continue
            seen.add(path)
            # The folder name keeps two files with the same name from looking identical.
            folder_name = os.path.basename(folder.rstrip(os.sep)) or folder
            found.append({
                "name": name,
                "path": path,
                "label": f"{name} ({folder_name})",
            })
    return found


def home_address():
    """The wifi address a phone in the house should type.

    We skip VPN and docker addresses. Those are not the home wifi.
    """
    best = None
    try:
        # /proc/net/route lists how this computer reaches other computers.
        # A destination of 00000000 is the normal door to the house network.
        with open("/proc/net/route", encoding="utf-8") as handle:
            next(handle)
            for line in handle:
                parts = line.split()
                if len(parts) < 8 or parts[1] != "00000000":
                    continue
                iface = parts[0]
                metric = int(parts[6])
                if iface.startswith(("docker", "br-", "wg", "veth", "lo")):
                    continue
                if best is None or metric < best[0]:
                    best = (metric, iface)
    except OSError:
        return None
    if not best:
        return None

    # Ask the chosen network plug for its address.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        info = struct.pack("256s", best[1].encode("utf-8")[:15])
        packed = fcntl_ioctl(sock, info)
        return socket.inet_ntoa(packed[20:24])
    except OSError:
        return None
    finally:
        sock.close()


def fcntl_ioctl(sock, info):
    """Read one network plug's address. Split out so the comment stays short."""
    import fcntl
    # 0x8915 is the kernel's name for "tell me this plug's address."
    return fcntl.ioctl(sock.fileno(), 0x8915, info)


class Handler(BaseHTTPRequestHandler):
    """Reads one web request and turns it into a trainer action."""
    
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # The default log is noisy. The trainer already prints the important parts.
        return

    def _send_bytes(self, code, body, content_type):
        """Send bytes back to the window or the phone."""
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(code, body, "application/json")

    def _send_page(self, name):
        # The phone asks for one page. The nav bar links are the other pages.
        try:
            body = page_html(name, SERVICE.snapshot()).encode("utf-8")
        except OSError as error:
            self._send(500, {"error": f"Could not open the help guide: {error}"})
            return
        self._send_bytes(code=200, body=body, content_type="text/html; charset=utf-8")

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw else {}

    def _send_export(self):
        """Send a copy of the training file. The live save stays where it is."""
        if not os.path.isfile(CHECKPOINT_PATH):
            self._send(404, {"error": "There is no saved training to export."})
            return
        with open(CHECKPOINT_PATH, "rb") as handle:
            data = handle.read()
        with SERVICE.lock:
            epoch = int(SERVICE.status.get("epoch") or 0)
        name = f"tiny_gpt_epoch{epoch}.pt"
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_tests_file(self):
        """Send the test history that belongs with the live training file."""
        with SERVICE.lock:
            tests = list(SERVICE.tests)
            epoch = int(SERVICE.status.get("epoch") or 0)
        body = json.dumps({"tests": tests}, ensure_ascii=False, indent=2).encode("utf-8")
        name = f"tiny_gpt_epoch{epoch}.tests.json"
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        # Each name is one page. The bar on the phone links to these.
        pages = {
            "/": "progress",
            "/index.html": "progress",
            "/progress": "progress",
            "/parameters": "parameters",
            "/test": "test",
            "/start": "start",
            "/help": "help",
        }
        if path in pages:
            # Opening a page is a click. Refreshing the numbers is not.
            SERVICE.note_user_action()
            self._send_page(pages[path])
            return
        if path == "/status":
            self._send(200, SERVICE.snapshot())
            return
        if path == "/texts":
            self._send(200, {"files": list_training_texts()})
            return
        if path == "/export":
            self._send_export()
            return
        if path == "/tests-file":
            self._send_tests_file()
            return
        self._send(404, {"error": "Unknown path."})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            if path == "/import":
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0:
                    self._send(400, {"error": "Choose a training file to import."})
                    return
                if length > 200 * 1024 * 1024:
                    self._send(400, {"error": "That training file is too large."})
                    return
                data = self.rfile.read(length)
                result = SERVICE.import_checkpoint(
                    data,
                    confirm_replace=self.headers.get("X-Confirm-Replace", "") in ("1", "true", "True", "yes"),
                    confirm_text=self.headers.get("X-Confirm-Text", "") or "",
                )
                self._send(200, result)
                return
            body = self._read_json()
            # A click leaves finished. Start and restart then set training
            # themselves when a new lesson actually begins.
            SERVICE.note_user_action()
            if path == "/start":
                result = SERVICE.start(
                    body.get("files") or [],
                    body.get("params") or {},
                    fresh=bool(body.get("fresh")),
                    confirm_replace=bool(body.get("confirm_replace")),
                    confirm_text=body.get("confirm_text") or "",
                )
            elif path == "/stop":
                result = SERVICE.stop()
            elif path == "/restart":
                result = SERVICE.restart()
            elif path == "/pause":
                result = SERVICE.pause()
            elif path == "/resume":
                result = SERVICE.resume()
            elif path == "/test":
                result = SERVICE.test(
                    body.get("prompt") or "",
                    int(body.get("max_new_tokens") or 80),
                )
            elif path == "/random-prompt":
                result = SERVICE.random_prompt()
            elif path == "/tests-import":
                result = SERVICE.replace_tests(body.get("tests") or [])
            else:
                self._send(404, {"error": "Unknown path."})
                return
            self._send(200, result)
        except Exception as error:
            self._send(400, {"error": str(error)})


class ReuseServer(ThreadingHTTPServer):
    """Let a new process reuse the room number right after the old one stops."""
    allow_reuse_address = True
    daemon_threads = True


def main():
    """Run one web listener and stop training before exiting."""
    global PAGE_URL

    shutdown_requested = threading.Event()

    def stop_from_signal(signum, frame):
        # Do not acquire the training lock inside a signal handler.
        shutdown_requested.set()

    signal.signal(signal.SIGTERM, stop_from_signal)
    signal.signal(signal.SIGINT, stop_from_signal)

    lan_host = home_address()
    PAGE_URL = f"http://{lan_host}:{PORT}" if lan_host else ""

    # One listener handles both localhost and home-network connections.
    httpd = ReuseServer(("0.0.0.0", PORT), Handler)
    httpd.timeout = 0.5

    print(
        f"[server] This computer: http://127.0.0.1:{PORT}",
        flush=True,
    )
    if PAGE_URL:
        print(f"[server] Home-network page: {PAGE_URL}", flush=True)

    try:
        while not shutdown_requested.is_set():
            httpd.handle_request()
    finally:
        print(
            "[server] Shutdown requested; stopping training and waiting for save.",
            flush=True,
        )
        SERVICE.stop()

        worker = SERVICE.thread
        if worker is not None and worker.is_alive():
            worker.join()

        httpd.server_close()
        print(
            "[server] Server stopped. Check earlier messages for any training errors.",
            flush=True,
        )


if __name__ == "__main__":
    main()
