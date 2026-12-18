# Tiny GPT Trainer

A simple, educational desktop application for training a **tiny character-level GPT-style model** locally and generating text from it.

For instructions and button descriptions, see the [user guide](HELP.md).
The browser help page uses the `Markdown` package; Python dependencies are
listed in [requirements.txt](requirements.txt).

- **Main directory**: `/mnt/LLM/projects/tkinter_tiny_gpt`
- **GUI file**: `tiny_gpt_trainer.py`
- **Tech stack**: Python, Tkinter, PyTorch
- **Goal**: Hands-on learning of tokenization, training loops, and text generation with a minimal transformer-style model.

## Project Structure

## Verified working configuration — December 6, 2026

Project directory:
`/mnt/LLM/projects/tkinter_tiny_gpt`

### Server management

The server runs independently through the user-level systemd service
`tiny-trainer.service`.

Start:
    systemctl --user start tiny-trainer.service

Status:
    systemctl --user status tiny-trainer.service --no-pager -l

Stop:
    systemctl --user stop tiny-trainer.service

Do not launch server.py or autostart.sh separately while using this service.

Starting the service loads an available checkpoint but leaves training idle.
Start or continue training explicitly through Tkinter or the browser.

Tkinter is a connection-only client. Closing Tkinter or a browser does not
stop the server or training.

The service remains enabled for automatic startup with the user service
manager. Automatic training continuation has been removed from autostart.sh.

### Browser parameters

Start and Parameters use settings from the actual running trainer.

- Loaded/imported model: use that model's parameters.
- Running, paused, stopped, or completed training: use its parameters.
- No loaded parameters: use FRESH_DEFAULTS.
- Start-page fields are editable; automatic refresh does not replace edits.
- Opening Start does not reset weights or change the loaded model.

### Training and early stopping

The trainer holds out the last 10% of each selected file for validation. It
builds one vocabulary for the training and validation text, and measures
validation loss before training, every 500 batches, and at each epoch end
(without evaluating twice at the same boundary). Short texts that cannot
provide both training and validation sequences are rejected.

The lowest observed validation loss and its matching model and optimizer are
saved in the checkpoint. Training stops after five validation checks without
an improvement greater than 0.0001, and restores the lowest-loss model.
Reaching the epoch limit also restores that model. A manual stop saves the
current state and retains the best model for subsequent continuation.
Training can still stop at the epoch limit before reaching a minimum, and
early stopping cannot guarantee the best possible model.

The browser's Test page starts with a random phrase from the training portion
of the selected text files. Use **Random training phrase** for another one,
or edit the prompt yourself. These prompts are drawn from text the model has
seen, so also try unfamiliar prompts when judging its output.

Older checkpoints are supported: existing character IDs are preserved and
missing characters are added. Because the validation split has changed, old
losses are not comparable; the loaded model is measured as a new baseline.
Changing the training text or sequence length also resets that baseline.
The saved optimizer's learning rate is updated to the selected value when
continuing. The initial validation can take several minutes on a CPU.

For a fresh start on the current four-core CPU, the default settings are a
reasonable starting point rather than a guaranteed optimum:
`d_model=128`, `num_heads=4`, `num_layers=2`, `dim_feedforward=512`,
`dropout=0.1`, `learning_rate=0.0003`, `batch_size=32`, `seq_len=64`,
`max_seq=64`, and `epochs=30`. Use representative, sufficiently large text
for the desired output. Compare runs using the same validation split; a
lower validation loss does not guarantee better generated text.

The Start screen keeps a loaded model's settings. Changing its architecture
requires confirmation and starts a fresh model; export the existing model
first if you want to keep it. The defaults do not replace a loaded model.

### Verified tests

- Independent service startup.
- Server starts idle rather than automatically resuming training.
- All four browser pages return successfully.
- Start and Parameters agree with the loaded model.
- Tkinter connects successfully.
- Closing Tkinter leaves the browser/server available.
- Idle server shutdown exits successfully without the previous timeout.

### Shutdown precautions

TimeoutStopSec=infinity is configured in:
`~/.config/systemd/user/tiny-trainer.service.d/90-graceful-stop.conf`

This removes systemd's stop deadline. A hung process may require manual
investigation.

Shutdown during active training has NOT yet been verified.
For now:
1. Select Stop Training.
2. Wait for confirmation that training stopped and the model was saved.
3. Stop the server service.

Current checkpoint continuation repeats the interrupted epoch rather than
resuming at the exact batch.

### Outstanding work

- Verify active-training shutdown and saving.
- Implement an actual per-test evaluation loss.
- Keep the current training-loss snapshot distinct from test loss.

The loss currently displayed with a generation test is a snapshot of
training loss, not a calculation of that test's performance.
