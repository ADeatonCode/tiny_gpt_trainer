# tiny_gpt_trainer.py
# ============================================================
# Phase B: Live Training Progress
# ============================================================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import json
import os
import shutil
import subprocess
import threading

# The window talks to the trainer process through this helper.
# The learning itself happens in server.py, not in this window.
import client

# The start screen may only use text files from this folder.
TEXTS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "texts"))

MESSAGE_COLORS = {
    "critical": "#c62828",
    "warning": "#9a7400",
    "progress": "#2e7d32",
    "idle": "#1565c0",
}


def _status_message_tone(status):
    """Choose a message color from the current trainer state."""
    message = (status.get("message") or "").lower()
    if status.get("error") or status.get("phase") == "error":
        return "critical"
    if (
        status.get("phase") == "paused"
        or message.startswith("pausing")
        or message.startswith("stopping")
    ):
        return "warning"
    if status.get("running") or status.get("phase") == "finished":
        return "progress"
    return "idle"


class TinyGPTTrainer:
    def __init__(self, root):
        self.root = root
        self.root.title("Tiny GPT Trainer")
        self.root.geometry("1100x920")

        self.container = tk.Frame(root)
        self.container.pack(fill="both", expand=True)

        self.current_frame = None
        self.is_training = False
        self.test_window = None
        self.latest_status = None
        self.run_files = []
        self.run_params = {}
        # Text boxes that show tests from this window and from phones.
        self.test_boxes = {}
        self._tests_text = None
        # Stops the "training finished" pop-up from showing more than once.
        self._saw_finish = False

        self.show_main_menu()
        # Wake the trainer after the window is on screen.
        self.root.after(200, self._connect_trainer)

    # ====================== Main Menu ======================
    def show_main_menu(self):
        if self.current_frame:
            self.current_frame.destroy()

        frame = tk.Frame(self.container)
        frame.pack(fill="both", expand=True, padx=40, pady=40)

        tk.Label(frame, text="Tiny GPT Trainer", font=("Arial", 22, "bold")).pack(pady=20)

        tk.Button(frame, text="Start New Training", width=30, height=2,
                  command=self.show_training_setup).pack(pady=15)

        tk.Button(frame, text="Continue Training", width=30, height=2,
                  command=self.continue_training).pack(pady=10)

        tk.Button(frame, text="Test Generation", width=30, height=2,
                  command=self.show_generation_screen).pack(pady=10)

        # Opens the live times, loss, and the settings of the running lesson.
        # The lesson keeps going. This button only opens the view.
        tk.Button(frame, text="View Training", width=30, height=2,
                  command=self.view_training).pack(pady=10)

        tk.Button(frame, text="Export Saved Training", width=30, height=2,
                  command=self.export_training).pack(pady=10)

        tk.Button(frame, text="Import Saved Training", width=30, height=2,
                  command=self.import_training).pack(pady=10)

        # Tells the user if the trainer process is awake.
        self.connection_label = tk.Label(frame, text="Looking for the trainer...", anchor="w")
        self.connection_label.pack(pady=(20, 4))
        # The address a phone on the home wifi can open.
        self.page_label = tk.Label(frame, text="", anchor="w", wraplength=980, justify="left")
        self.page_label.pack(pady=(0, 10))

        self.current_frame = frame
        self._refresh_connection_label()

    # ====================== Training Setup ======================
    def show_training_setup(self, review=False):
        if self.current_frame:
            self.current_frame.destroy()

        frame = tk.Frame(self.container)
        frame.pack(fill="both", expand=True, padx=30, pady=20)

        title = "Training Settings" if review else "Training Setup"
        tk.Label(frame, text=title, font=("Arial", 16, "bold")).pack(pady=15)
        if review:
            tk.Label(frame, text="Training is still running. These are the settings for this run.",
                     anchor="w").pack(fill="x")

        tk.Label(frame, text="Training Text Files:").pack(anchor="w")
        if not review:
            # Keep the last lesson's text. An empty list made Start Over
            # flash the button and then refuse to begin.
            self.training_files = self._saved_training_files()
        self.data_path_var = tk.StringVar()
        path_entry = tk.Entry(frame, textvariable=self.data_path_var, width=80)
        path_entry.pack(pady=5)
        if not review:
            tk.Button(frame, text="Browse", command=self.browse_file).pack()
        else:
            path_entry.config(state="readonly")

        tk.Label(frame, text="Selected files:").pack(anchor="w", pady=(8, 0))
        self.file_listbox = tk.Listbox(
            frame, height=3, width=80, selectmode=tk.EXTENDED
        )
        self.file_listbox.pack(pady=5, fill="x")
        shown = self.run_files if review else self.training_files
        for path in shown:
            self.file_listbox.insert(tk.END, path)
        if not review:
            tk.Button(
                frame, text="Unselect Selected", command=self.unselect_files
            ).pack(anchor="w")

        params = tk.Frame(frame)
        params.pack(fill="x", pady=(8, 0))
        fields = [
            ("d_model", 128, 0, 0),
            ("num_heads", 4, 1, 0),
            ("num_layers", 2, 2, 0),
            ("dropout", 0.1, 3, 0),
            ("learning_rate", 0.0003, 4, 0),
            ("dim_feedforward", 512, 5, 0),
            ("batch_size", 32, 0, 1),
            ("seq_len", 64, 1, 1),
            ("max_seq", 64, 2, 1),
            ("epochs", 30, 3, 1),
        ]
        
        for name, default, row, column in fields:
            if review:
                value = self.run_params.get(name, default)
            else:
                # Keep what the user typed on this visit, or fall back to last run
                if hasattr(self, name):
                    value = getattr(self, name).get()
                else:
                    value = self.run_params.get(name, default)

            self.create_param(params, name, value, row, column, store=True, readonly=review)
        
        if review:
            tk.Button(frame, text="Back to Training", command=self.show_training_screen).pack(pady=20)
        else:
            self.setup_note = tk.Label(
                frame, text="", fg=MESSAGE_COLORS["idle"],
                wraplength=900, justify="left", anchor="w"
            )
            self.setup_note.pack(fill="x", pady=(12, 0))
            tk.Label(
                frame,
                text="Start Training continues a compatible saved lesson, or starts fresh if none is saved. Start Over discards the saved model and starts from scratch.",
                wraplength=900, justify="left", anchor="w",
            ).pack(fill="x", pady=(4, 0))
            tk.Button(frame, text="Start Over", bg="#4CAF50", fg="white",
                      command=lambda: self.start_training(fresh=True)).pack(pady=(16, 5))
            tk.Button(frame, text="Start Training",
                      command=lambda: self.start_training(fresh=False)).pack(pady=5)
            tk.Button(frame, text="Export Saved Training",
                      command=self.export_training).pack(pady=5)
            tk.Button(frame, text="Import Saved Training",
                      command=self.import_training).pack(pady=5)
            tk.Button(frame, text="Back", command=self.show_main_menu).pack()

        self.current_frame = frame

    def create_param(self, parent, name, default, row, column, store=True, readonly=False):
        tk.Label(parent, text=name, width=16, anchor="w").grid(
            row=row, column=column * 2, sticky="w", padx=(0, 6), pady=3
        )
        var = tk.StringVar()
        entry = tk.Entry(parent, textvariable=var, width=12)
        entry.grid(row=row, column=column * 2 + 1, sticky="w", padx=(0, 24), pady=3)
        var.set(str(default))
        if readonly:
            entry.config(state="readonly", readonlybackground="white")
        if store:
            setattr(self, name, var)
    def read_param(self, name, cast):
        raw = getattr(self, name).get().strip()
        try:
            return cast(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number.")
    
    def _path_in_texts(self, path):
        """The file inside the texts folder, or nothing if it lives somewhere else."""
        if not path or not os.path.exists(path):
            return None
        real = os.path.realpath(path)
        root = os.path.realpath(TEXTS_DIR)
        try:
            inside = os.path.commonpath([real, root]) == root
        except ValueError:
            inside = False
        if inside and os.path.isfile(real):
            return real
        return None

    def _saved_training_files(self):
        """The lesson's text files that live in the texts folder."""
        try:
            picture = client.status()
        except Exception:
            return []
        self._remember_run(picture)
        paths = []
        for path in self.run_files:
            kept = self._path_in_texts(path)
            if kept and kept not in paths:
                paths.append(kept)
        return paths

    def _note_setup(self, text, tone="warning"):
        """Leave the reason on the setup screen. A dialog alone is easy to miss."""
        label = getattr(self, "setup_note", None)
        if label is None:
            return
        try:
            if label.winfo_exists():
                label.config(text=text, fg=MESSAGE_COLORS[tone])
        except Exception:
            pass

    def selected_paths(self):
        """Files in the list, plus a path typed in the box, limited to the texts folder."""
        self._outside_text = ""
        paths = []
        for path in list(getattr(self, "training_files", [])):
            kept = self._path_in_texts(path)
            if kept and kept not in paths:
                paths.append(kept)
        typed = ""
        var = getattr(self, "data_path_var", None)
        if var is not None:
            try:
                typed = var.get().strip()
            except Exception:
                typed = ""
        if typed:
            kept = self._path_in_texts(typed)
            if kept and kept not in paths:
                paths.append(kept)
            elif kept is None:
                self._outside_text = typed
        return paths

    def browse_file(self):
        paths = filedialog.askopenfilenames(
            title="Select text files from the texts folder",
            initialdir=TEXTS_DIR,
            filetypes=[("Text files", "*.txt")],
        )
        if not paths:
            return

        refused = False
        for path in paths:
            kept = self._path_in_texts(path)
            if kept and kept not in self.training_files:
                self.training_files.append(kept)
                self.file_listbox.insert(tk.END, kept)
            elif not kept:
                refused = True
        if refused:
            self._note_setup("Only files in the texts folder can be used.")
        self.data_path_var.set("")

    def unselect_files(self):
        """Remove the highlighted files from this lesson's selection."""
        for index in reversed(self.file_listbox.curselection()):
            path = self.file_listbox.get(index)
            self.file_listbox.delete(index)
            if path in self.training_files:
                self.training_files.remove(path)

    # ====================== Training ======================
    def _connect_trainer(self):
        """Start the trainer process if it is not already running.

        The window does not shut the process down when it closes.
        """
        try:
            client.ensure_server()
        except Exception as error:
            messagebox.showerror("Trainer", str(error))
            return
        self._refresh_connection_label()

    def _refresh_connection_label(self):
        """Update the main-menu line that says if the trainer is awake."""
        label = getattr(self, "connection_label", None)
        if label is None or not label.winfo_exists():
            return
        try:
            picture = client.status()
        except Exception:
            label.config(text="Trainer process is not running.")
            return
        if picture.get("running"):
            label.config(text="Trainer process is learning in the background.")
        elif picture.get("has_checkpoint"):
            label.config(text="Trainer process is awake. A saved model is ready.")
        else:
            label.config(text="Trainer process is awake.")
        page = getattr(self, "page_label", None)
        if page is not None and page.winfo_exists():
            url = picture.get("page_url") or ""
            if url:
                page.config(text=f"On a phone or another computer, open {url}")
            else:
                page.config(text="")

    def _current_params(self):
        """Read the number boxes into a plain dictionary the trainer understands."""
        return {
            "d_model": self.read_param("d_model", int),
            "num_heads": self.read_param("num_heads", int),
            "num_layers": self.read_param("num_layers", int),
            "dropout": self.read_param("dropout", float),
            "learning_rate": self.read_param("learning_rate", float),
            "dim_feedforward": self.read_param("dim_feedforward", int),
            "batch_size": self.read_param("batch_size", int),
            "seq_len": self.read_param("seq_len", int),
            "max_seq": self.read_param("max_seq", int),
            "epochs": self.read_param("epochs", int),
        }

    def view_training(self):
        """Open the progress screen for the lesson that is already running.

        Closing this window, or going back to the menu, does not stop it.
        """
        try:
            client.ensure_server()
            picture = client.status()
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return
        self._remember_run(picture)
        self.is_training = bool(picture.get("running"))
        self.show_training_screen()

    def _remember_run(self, picture):
        """Keep the files and the knobs so the progress screen can show them."""
        self.latest_status = picture
        self.run_files = list(picture.get("files") or [])
        params = picture.get("params") or {}
        self.run_params = {name: str(value) for name, value in params.items()}

    def start_training(self, fresh=False):
        """Send the files and settings to the trainer process."""
        paths = self.selected_paths()
        if getattr(self, "_outside_text", ""):
            note = "Only files in the texts folder can be used."
            self._note_setup(note)
            messagebox.showerror("Error", note)
            return
        missing = [path for path in paths if not os.path.exists(path)]
        if not paths or missing:
            note = "Add a text file first. Use Browse, or type the full path in the box."
            if missing:
                note = "This file was not found: " + missing[0]
            self._note_setup(note)
            messagebox.showerror("Error", note)
            return
        try:
            client.ensure_server()
            params = self._current_params()
            picture = client.status()
            confirmed = self._confirm_new_training(picture, params, fresh)
            if confirmed is None:
                return
            confirm_replace, confirm_text = confirmed
            client.start_training(
                paths, params, fresh=fresh,
                confirm_replace=confirm_replace, confirm_text=confirm_text,
            )
        except Exception as error:
            self._note_setup(str(error), "critical")
            messagebox.showerror("Error", str(error))
            return

        self.is_training = True
        self._saw_finish = False
        self.run_files = list(paths)
        self.run_params = {name: str(value) for name, value in params.items()}
        self.show_training_screen()

    def _numbers_differ(self, left, right):
        try:
            return abs(float(left) - float(right)) > 1e-9
        except (TypeError, ValueError):
            return str(left) != str(right)

    def _shape_changed(self, picture, params):
        if not picture.get("has_checkpoint"):
            return False
        saved = picture.get("params") or {}
        keys = ("d_model", "num_heads", "num_layers", "dropout", "dim_feedforward", "max_seq")
        return any(self._numbers_differ(saved.get(key), params.get(key)) for key in keys)

    def _lesson_risk(self, picture):
        try:
            epochs = int(picture.get("total_epochs") or 0)
            done = int(picture.get("epoch") or 0)
        except (TypeError, ValueError):
            return ""
        if picture.get("phase") == "finished" or (epochs and done >= epochs):
            return "finished"
        if epochs and (done >= max(1, epochs - 1) or done / epochs >= 0.75):
            return "near"
        return ""

    def _confirm_new_training(self, picture, params, fresh):
        """Ask before a new lesson throws away a saved one. None means keep it."""
        changed = self._shape_changed(picture, params)
        risk = self._lesson_risk(picture)
        needs_warning = picture.get("has_checkpoint") and (
            (not fresh and changed) or fresh
        )
        if not needs_warning:
            return False, ""
        if not fresh and changed:
            message = (
                "Parameters have changed. If you continue the old training will be lost "
                "and the new training will start from scratch. Do you wish to continue?"
            )
        else:
            message = (
                "This will throw away the saved model and start from scratch. "
                "Do you wish to continue?"
            )
        if not messagebox.askyesno(
            "Replace saved model", message, default=messagebox.NO, parent=self.root
        ):
            self._note_setup("The saved model was kept.")
            return None
        if risk not in ("finished", "near"):
            return True, ""
        epoch = picture.get("epoch") or 0
        total = picture.get("total_epochs") or 0
        if risk == "finished":
            detail = (
                f"This model has finished {epoch} of {total} epochs. "
                "Replacing it cannot be undone."
            )
        else:
            detail = (
                f"This model is on epoch {epoch} of {total}, nearly finished. "
                "Replacing it cannot be undone."
            )
        typed = simpledialog.askstring(
            "Type YES",
            detail + "\n\nType YES in this box and press OK. The new training starts after that.",
            parent=self.root,
        )
        if (typed or "").strip().upper() != "YES":
            self._note_setup("The saved model was kept.")
            return None
        return True, "YES"

    def export_training(self):
        """Copy the saved training to a file the user chooses."""
        try:
            client.ensure_server()
            picture = client.status()
        except Exception as error:
            messagebox.showerror("Export", str(error))
            return
        if not picture.get("has_checkpoint"):
            messagebox.showerror("Export", "There is no saved training to export.")
            return
        live = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "tiny_gpt.pt")
        if not os.path.isfile(live):
            messagebox.showerror("Export", "There is no saved training to export.")
            return
        epoch = picture.get("epoch") or 0
        path = filedialog.asksaveasfilename(
            title="Export the saved training",
            initialdir=os.path.dirname(live),
            initialfile=f"tiny_gpt_epoch{epoch}.pt",
            defaultextension=".pt",
            filetypes=[("Training file", "*.pt"), ("All files", "*.*")],
        )
        if not path:
            return
        if os.path.abspath(path) == os.path.abspath(live):
            messagebox.showerror(
                "Export",
                "Choose a different file. That one is the live training.",
            )
            return
        shutil.copy2(live, path)
        history_path = os.path.splitext(path)[0] + ".tests.json"
        with open(history_path, "w", encoding="utf-8") as handle:
            json.dump({"tests": picture.get("tests") or []}, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        messagebox.showinfo(
            "Export",
            "Exported the training file and its test history.\n"
            "Keep both files together. The history file is:\n"
            + os.path.basename(history_path),
        )

    def import_training(self):
        """Load an exported training file and make it the live save."""
        path = filedialog.askopenfilename(
            title="Import a saved training",
            filetypes=[("Training file", "*.pt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            client.ensure_server()
            picture = client.status()
            if picture.get("running"):
                messagebox.showerror("Import", "Training is running. Stop it before importing.")
                return
            confirm_replace = False
            confirm_text = ""
            if picture.get("has_checkpoint"):
                risk = self._lesson_risk(picture)
                if not messagebox.askyesno(
                    "Import training",
                    "Importing replaces the training that is loaded now. Do you wish to continue?",
                    default=messagebox.NO,
                    parent=self.root,
                ):
                    return
                confirm_replace = True
                if risk in ("finished", "near"):
                    epoch = picture.get("epoch") or 0
                    total = picture.get("total_epochs") or 0
                    if risk == "finished":
                        detail = (
                            f"This model has finished {epoch} of {total} epochs. "
                            "Replacing it cannot be undone."
                        )
                    else:
                        detail = (
                            f"This model is on epoch {epoch} of {total}, nearly finished. "
                            "Replacing it cannot be undone."
                        )
                    typed = simpledialog.askstring(
                        "Keep this training",
                        detail + "\n\nType YES to replace it with the imported training.",
                        parent=self.root,
                    )
                    if (typed or "").strip().upper() != "YES":
                        return
                    confirm_text = "YES"
            with open(path, "rb") as handle:
                data = handle.read()
            result = client.import_training(data, confirm_replace, confirm_text)
            history_path = os.path.splitext(path)[0] + ".tests.json"
            note = " No test history file was next to it."
            if os.path.isfile(history_path):
                try:
                    with open(history_path, encoding="utf-8") as handle:
                        payload = json.load(handle)
                    items = payload.get("tests") if isinstance(payload, dict) else payload
                    client.replace_tests(items or [])
                    note = " The test history came in with it."
                except Exception as error:
                    note = " The training loaded, but the test history did not. " + str(error)
        except Exception as error:
            messagebox.showerror("Import", str(error))
            return
        messagebox.showinfo("Import", (result.get("message") or "Imported the training file.") + note)
        self._refresh_connection_label()
        try:
            picture = client.status()
        except Exception:
            return
        self._remember_run(picture)
        self.is_training = bool(picture.get("running"))
        self._saw_finish = picture.get("phase") == "finished"
        self.show_training_screen()

    def continue_training(self):
        """Open the save file and keep learning from where it left off."""
        try:
            client.ensure_server()
            client.restart_training()
        except Exception as error:
            label = getattr(self, "connection_label", None)
            if label is not None:
                try:
                    if label.winfo_exists():
                        label.config(text=str(error))
                except Exception:
                    pass
            messagebox.showerror("Error", str(error))
            return
        self.is_training = True
        self._saw_finish = False
        self.show_training_screen()

    def _poll_status(self):
        """Ask the trainer for progress and paint it on the screen.

        If the user leaves this screen, the questions stop.
        The trainer itself keeps going.
        """
        if not getattr(self, "status_frame", None) or not self.status_frame.winfo_exists():
            return
        try:
            picture = client.status()
        except Exception as error:
            self._set_training_message(
                f"Cannot reach the trainer. {error}", "critical"
            )
            self.root.after(1000, self._poll_status)
            return

        was_running = self.is_training
        self.is_training = bool(picture.get("running"))
        self._remember_run(picture)
        self._apply_training_status(picture)
        self._show_shared_tests(picture.get("tests"))
        if picture.get("message"):
            self._set_training_message(
                picture["message"], _status_message_tone(picture)
            )
        elif picture.get("error"):
            self._set_training_message(
                picture["error"], _status_message_tone(picture)
            )
        if was_running and picture.get("phase") == "finished" and not self._saw_finish:
            self._saw_finish = True
            messagebox.showinfo("Done", "Training completed!")
            self.show_generation_screen()
            return
        self.root.after(400, self._poll_status)

    def _apply_training_status(self, status):
        """Copy one progress sheet into the boxes on the training screen."""
        self.latest_status = status
        if not getattr(self, "status_frame", None) or not self.status_frame.winfo_exists():
            return

        epoch = status.get("epoch") or 0
        total = status.get("total_epochs") or 0
        if "phase" in self.status_vars:
            self.status_vars["phase"].set(status.get("phase") or "idle")
        if total:
            self.status_vars["epoch"].set(f"{epoch}/{total}")
            self.status_vars["batch"].set(f"{status.get('batch') or 0}/{status.get('total_batches') or 0}")
            self.status_vars["loss"].set(f"{float(status.get('loss') or 0):.4f}")
            val_loss = status.get("val_loss")
            self.status_vars["val_loss"].set(f"{float(val_loss):.4f}" if val_loss is not None else "")
            self.status_vars["speed"].set(f"{float(status.get('speed') or 0):.2f}")
            self.status_vars["elapsed"].set(status.get("elapsed_str") or "0d 0h 0m 0s")
            self.status_vars["epoch_eta"].set(status.get("epoch_eta_str") or "0d 0h 0m 0s")
            self.status_vars["overall_eta"].set(status.get("overall_eta_str") or "0d 0h 0m 0s")

        # The knobs stay in view while the numbers tick.
        params = status.get("params") or {}
        for name, var in getattr(self, "live_param_vars", {}).items():
            if name in params:
                var.set(str(params[name]))
        files = status.get("files") or []
        if getattr(self, "live_files_var", None) is not None:
            self.live_files_var.set("\n".join(files) if files else "(no files yet)")

        completed = "\n".join(status.get("completed_lines") or [])
        if self.completed_box.winfo_exists() and completed != self._completed_text:
            self._completed_text = completed
            self.completed_box.config(state="normal")
            self.completed_box.delete("1.0", tk.END)
            self.completed_box.insert(tk.END, completed)
            self.completed_box.config(state="disabled")

    def _set_training_message(self, message, tone="idle"):
        if getattr(self, "status_frame", None) and self.status_frame.winfo_exists():
            self.training_message.set(message)
            self.training_message_label.config(fg=MESSAGE_COLORS[tone])

    # ====================== Training Screen ======================
    def show_training_screen(self):
        if self.current_frame:
            self.current_frame.destroy()

        frame = tk.Frame(self.container)
        frame.pack(fill="both", expand=True, padx=30, pady=20)

        heading = "Training in Progress" if self.is_training else "Loaded training"
        tk.Label(frame, text=heading, font=("Arial", 16, "bold")).pack(pady=10)

        # The files and knobs for this lesson. They sit above the clock.
        tk.Label(frame, text="Training parameters", font=("Arial", 12, "bold")).pack(anchor="w")
        self.live_files_var = tk.StringVar(value="\n".join(self.run_files) or "(no files yet)")
        tk.Label(frame, textvariable=self.live_files_var, anchor="w", justify="left").pack(fill="x", pady=(0, 4))
        param_frame = tk.Frame(frame)
        param_frame.pack(fill="x", pady=(0, 8))
        self.live_param_vars = {}
        live_fields = [
            ("d_model", 0, 0),
            ("num_heads", 1, 0),
            ("num_layers", 2, 0),
            ("dropout", 3, 0),
            ("learning_rate", 4, 0),
            ("dim_feedforward", 0, 1),
            ("batch_size", 1, 1),
            ("seq_len", 2, 1),
            ("max_seq", 3, 1),
            ("epochs", 4, 1),
        ]
        for name, row, column in live_fields:
            self.live_param_vars[name] = self._make_status_field(
                param_frame, name, row, column, value=str(self.run_params.get(name, ""))
            )

        self.status_frame = tk.Frame(frame)
        self.status_frame.pack(fill="x", pady=(4, 8))
        self.status_vars = {}
        fields = [
            ("Phase", "phase", 0, 0),
            ("Epoch", "epoch", 1, 0),
            ("Batch", "batch", 2, 0),
            ("Loss", "loss", 3, 0),
            ("s/batch", "speed", 4, 0),
            ("Elapsed", "elapsed", 0, 1),
            ("Epoch ETA", "epoch_eta", 1, 1),
            ("Overall ETA", "overall_eta", 2, 1),
            ("Val Loss", "val_loss", 3, 1),
        ]
        for label, key, row, column in fields:
            self.status_vars[key] = self._make_status_field(self.status_frame, label, row, column)

        self.training_message = tk.StringVar(value="Starting...")
        self.training_message_label = tk.Label(
            frame, textvariable=self.training_message, anchor="w",
            fg=MESSAGE_COLORS["idle"],
        )
        self.training_message_label.pack(fill="x", pady=(0, 6))

        tk.Label(frame, text="Completed epochs:").pack(anchor="w")
        self.completed_box = tk.Text(frame, height=4, width=100, font=("Courier", 10), wrap="none")
        self.completed_box.pack(pady=5, fill="both", expand=True)
        self.completed_box.config(state="disabled")
        self._completed_text = ""

        # Pause & Test button
        tk.Button(frame, text="Pause & Test Model", bg="#FF9800", fg="white",
                  command=self.pause_and_test).pack(pady=15)

        tk.Button(frame, text="Stop Training", bg="#f44336", fg="white",
                  command=self.stop_training).pack(pady=5)

        tk.Button(frame, text="View Settings",
                  command=lambda: self.show_training_setup(review=True)).pack(pady=5)

        tk.Button(frame, text="Export Saved Training",
                  command=self.export_training).pack(pady=5)

        tk.Button(frame, text="Import Saved Training",
                  command=self.import_training).pack(pady=5)

        # Leave the progress screen. The lesson keeps running.
        tk.Button(frame, text="Back to Menu", command=self.show_main_menu).pack(pady=5)

        # Tests asked by this window or by a phone show up here.
        tk.Label(frame, text="Tests from every screen:").pack(anchor="w", pady=(8, 0))
        self._test_history_buttons(frame)
        tests_box = tk.Text(frame, height=5, width=100, font=("Courier", 10), wrap="word")
        tests_box.pack(pady=5, fill="x")
        tests_box.config(state="disabled")
        self.test_boxes["training"] = tests_box

        self.current_frame = frame
        self._poll_status()

    def _make_status_field(self, parent, label, row, column, value=""):
        tk.Label(parent, text=label, width=16, anchor="w").grid(
            row=row, column=column * 2, sticky="w", padx=(0, 6), pady=4
        )
        var = tk.StringVar()
        entry = tk.Entry(parent, textvariable=var, width=16, state="readonly",
                         readonlybackground="white")
        entry.grid(row=row, column=column * 2 + 1, sticky="we", padx=(0, 28), pady=4)
        # Set the text after the box exists, or the box can stay blank.
        var.set(value)
        return var

    def pause_and_test(self):
        """Ask the trainer to pause, then open the test window when it is ready."""
        if self.test_window is not None and self.test_window.winfo_exists():
            self.test_window.lift()
            return
        try:
            client.pause_training()
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return
        self._set_training_message("Pausing after the current batch...", "warning")
        self._watch_for_pause()

    def _watch_for_pause(self):
        """Wait until the trainer says it is safe to test."""
        try:
            picture = client.status()
        except Exception as error:
            self._set_training_message(str(error), "critical")
            return
        if picture.get("paused"):
            self.open_test_window()
            return
        if not picture.get("running"):
            self.open_test_window()
            return
        self.root.after(200, self._watch_for_pause)

    def stop_training(self):
        """Tell the trainer to stop and save. The window can leave.

        The process keeps running in the background until the save is done.
        """
        try:
            client.stop_training()
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return
        self.is_training = False
        self.close_test_window()
        self.show_main_menu()
        self._refresh_connection_label()

    def open_test_window(self):
        """Open the test window. The model stays inside the trainer process."""
        if self.test_window is not None and self.test_window.winfo_exists():
            self.test_window.lift()
            return

        self._set_training_message(
            "Paused for testing. Close the test window to resume.", "warning"
        )

        window = tk.Toplevel(self.root)
        window.title("Test Generation")
        window.geometry("640x560")
        window.protocol("WM_DELETE_WINDOW", self.close_test_and_resume)
        self.test_window = window

        tk.Label(window, text="Test Generation", font=("Arial", 16, "bold")).pack(pady=10)
        tk.Label(window, text="Enter prompt:").pack(anchor="w", padx=20)
        self.prompt_var = tk.StringVar(value="To be or not")
        tk.Entry(window, textvariable=self.prompt_var, width=60).pack(pady=5)

        tk.Button(window, text="Generate", command=self.generate).pack(pady=10)

        self.output_box = tk.Text(window, height=8, width=70)
        self.output_box.pack(pady=10)

        tk.Label(window, text="Tests from every screen:").pack(anchor="w", padx=20)
        self._test_history_buttons(window, padx=20)
        tests_box = tk.Text(window, height=6, width=70, wrap="word")
        tests_box.pack(pady=6)
        tests_box.config(state="disabled")
        self.test_boxes["popup"] = tests_box

        tk.Button(window, text="Back to Training", command=self.close_test_and_resume).pack(pady=10)

    def close_test_window(self):
        window = self.test_window
        if window is None:
            return
        self.test_window = None
        if window.winfo_exists():
            window.destroy()

    def close_test_and_resume(self):
        """Close the test window and tell the trainer to keep learning."""
        self.close_test_window()
        try:
            client.resume_training()
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return
        self._set_training_message("Resuming training...", "progress")

    # ====================== Generation Screen ======================
    def show_generation_screen(self):
        if self.current_frame:
            self.current_frame.destroy()

        frame = tk.Frame(self.container)
        frame.pack(fill="both", expand=True, padx=30, pady=20)

        tk.Label(frame, text="Test Generation", font=("Arial", 16, "bold")).pack(pady=10)

        tk.Label(frame, text="Enter prompt:").pack(anchor="w")
        self.prompt_var = tk.StringVar(value="To be or not")
        tk.Entry(frame, textvariable=self.prompt_var, width=60).pack(pady=5)

        tk.Button(frame, text="Generate", command=self.generate).pack(pady=10)

        self.output_box = tk.Text(frame, height=8, width=70)
        self.output_box.pack(pady=10)

        tk.Label(frame, text="Tests from every screen:").pack(anchor="w")
        self._test_history_buttons(frame)
        tests_box = tk.Text(frame, height=8, width=70, wrap="word")
        tests_box.pack(pady=6, fill="both", expand=True)
        tests_box.config(state="disabled")
        self.test_boxes["generation"] = tests_box

        tk.Button(frame, text="Back to Menu", command=self.show_main_menu).pack(pady=10)

        self.current_frame = frame
        self._poll_shared_tests()

    def generate(self):
        """Send the prompt to the trainer process and show the answer.

        The work happens in the process, so we wait on a side thread.
        The window stays clickable.
        """
        prompt = self.prompt_var.get()
        if not prompt:
            messagebox.showwarning("Warning", "Type a prompt first.")
            return

        def work():
            try:
                result = client.test_model(prompt, max_new_tokens=80)
            except Exception as error:
                result = str(error)
            self.root.after(0, lambda text=result: self._show_generated(text))

        threading.Thread(target=work, daemon=True).start()

    def _poll_shared_tests(self):
        """Keep the test list fresh when the training screen is not open.

        The training screen already asks for status. This covers the test page.
        """
        box = self.test_boxes.get("generation")
        if box is None or not box.winfo_exists():
            return
        try:
            picture = client.status()
        except Exception:
            self.root.after(1000, self._poll_shared_tests)
            return
        self._show_shared_tests(picture.get("tests"))
        self.root.after(1000, self._poll_shared_tests)

    def _test_history_buttons(self, parent, padx=0):
        """Save the test list to a file, or send it to the printer."""
        row = tk.Frame(parent)
        row.pack(anchor="w", pady=(0, 6), padx=padx)
        tk.Button(row, text="Save Test History", command=self.save_test_history).pack(side="left", padx=(0, 8))
        tk.Button(row, text="Print Test History", command=self.print_test_history).pack(side="left")

    def _tests_plain(self, tests):
        """A readable copy of the tests, one block per test."""
        items = list(tests or [])
        if not items:
            return "No tests yet.\n"
        blocks = []
        for number, item in enumerate(items, start=1):
            rows = [f"Test {number}", f"Prompt: {item.get('prompt', '')}"]
            if item.get("loss") is not None:
                rows.append(f"Loss {float(item['loss']):.4f}")
            rows.append(item.get("result") or "")
            blocks.append("\n".join(rows))
        return "\n\n".join(blocks) + "\n"

    def save_test_history(self):
        """Write the test list to a text file the user chooses."""
        try:
            picture = client.status()
        except Exception as error:
            messagebox.showerror("Tests", str(error))
            return
        path = filedialog.asksaveasfilename(
            title="Save the test history",
            initialfile="test_history.txt",
            defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(self._tests_plain(picture.get("tests")))
        except Exception as error:
            messagebox.showerror("Tests", str(error))
            return
        messagebox.showinfo("Tests", "Saved the test history.")

    def print_test_history(self):
        """Send the test list to the printer on this computer."""
        try:
            picture = client.status()
        except Exception as error:
            messagebox.showerror("Tests", str(error))
            return
        path = "/tmp/tiny_gpt_test_history.txt"
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(self._tests_plain(picture.get("tests")))
            subprocess.run(["lp", path], check=True, timeout=20)
        except Exception:
            messagebox.showinfo(
                "Print",
                "No printer answered. Use Save Test History, then print that file.",
            )
            return
        messagebox.showinfo("Print", "Sent the test history to the printer.")

    def _show_shared_tests(self, tests):
        """Write the shared test list into every box that is still on screen."""
        lines = []
        for item in tests or []:
            lines.append(f"Prompt: {item.get('prompt', '')}")
            if item.get("loss") is not None:
                lines.append(f"Loss {float(item['loss']):.4f}")
            lines.append(item.get("result", ""))
            lines.append("")
        text = "\n".join(lines).rstrip() or "No tests yet."
        if text == self._tests_text:
            return
        self._tests_text = text
        for key, box in list(self.test_boxes.items()):
            if box is None or not box.winfo_exists():
                self.test_boxes.pop(key, None)
                continue
            box.config(state="normal")
            box.delete("1.0", tk.END)
            box.insert(tk.END, text)
            box.config(state="disabled")

    def _show_generated(self, result):
        if not getattr(self, "output_box", None) or not self.output_box.winfo_exists():
            return
        self.output_box.delete("1.0", tk.END)
        self.output_box.insert(tk.END, result)

    # ====================== Main ======================
if __name__ == "__main__":
    root = tk.Tk()
    app = TinyGPTTrainer(root)
    root.mainloop()
