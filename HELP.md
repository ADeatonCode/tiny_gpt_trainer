# Tiny GPT Trainer: User Guide

## What this program does

Tiny GPT Trainer is a local, educational text-generation program. It reads
plain-text files and trains a small character-level model to predict the next
character. After training, you can give it a prompt and see how it continues.
It is not a full-size chat assistant: its output may be repetitive, incorrect,
or resemble its source material. It does not look up facts.

The trainer runs as a background service on the computer with the text files.
The browser pages and the Tkinter desktop window are controls for that same
service and share one active model, progress display, and test history.
Closing a browser tab or the desktop window does **not** stop training.

**Protect your work:** there is one live checkpoint. Starting over or
importing a different model can replace it. Export a copy first. Use only text
you have permission to use, and import model files only from sources you
trust.

## Opening the program

On the trainer computer, open <http://127.0.0.1:8765> in a browser. The desktop
window displays a home-network address that another device on the same network
can use; the address can change with the network.

The server listens on the network and does not provide a login. Use it only on
a trusted network; anyone who can reach it may be able to view data or control
training.

The desktop application is `tiny_gpt_trainer.py`. It connects to the service;
it does not start a second trainer. To check or start the service on this
computer, use:

```sh
systemctl --user status tiny-trainer.service --no-pager -l
systemctl --user start tiny-trainer.service
```

Starting the service does not automatically start training. If the service is
already managed by systemd, do not separately launch `server.py` or
`autostart.sh`.

## Quick start: train a new model

1. Put one or more UTF-8 `.txt` files in
   `/mnt/LLM/projects/texts`. Use representative, reasonably clean material
   for the type of text you want the model to produce.
2. Open the browser's **Start** page. Check the files you want to use.
3. Review the settings. When a model is already loaded, the fields show that
   model's settings rather than the fresh-start defaults.
4. Export the existing model first if you want to keep it. Choose **Start
   over** to train from scratch, and follow the confirmation prompts.
   **Start training** instead attempts to continue a compatible saved model.
5. On **Progress**, watch the loss, validation loss, and status message.
   Initial validation happens before the first training batch, so progress
   can remain at zero for a while.
6. When training stops, open **Test**, enter a prompt, and select **Generate**.
   Try several prompts and check the output yourself.
7. Export the finished model if you want a separate backup.

Use the equivalent **Start New Training** screen in the desktop app if you
prefer. Its **Browse** button selects files from the texts folder. To remove
files from the selection, highlight them in **Selected files** and choose
**Unselect Selected**.

## Browser controls

The navigation bar opens **Progress**, **Parameters**, **Test**, **Start**,
and **Help**. Help opens this guide. Moving between pages does not stop training.

### Progress page

The display refreshes while the page is open:

| Field | Meaning |
| --- | --- |
| Phase | Whether the trainer is idle, training, paused, finished, or reporting an error. Read the message for details. |
| Epoch | Current pass through the training examples and the configured maximum. An early-stopped run can finish before the maximum. |
| Batch | Current group of examples and the number of batches in the epoch. |
| Loss | Running average training loss for the current epoch. Lower is generally better, but small changes are normal. |
| Val Loss | Loss measured on held-out text. It updates only at validation checks; after early stopping it shows the restored best loss. |
| Seconds per batch | Estimated average time per batch, including periodic work such as validation. |
| Elapsed | Accumulated training time; pauses are excluded. |
| Epoch time left / Overall time left | Estimates, not deadlines. They can be inaccurate or remain visible after early stopping. |
| Finished epochs | Summary of completed epochs. A partially completed epoch is not listed as finished. |

Buttons:

- **Pause** requests a pause after the current batch. Wait for the paused
  status; validation or saving can delay the response.
- **Resume** continues a paused run. If no run is active, it attempts to
  continue the saved model.
- **Stop and save** requests a stop and saves the current state. Wait for the
  stopped/saved message before shutting down the service.
- **Continue saved model** starts another run from the saved checkpoint using
  its stored files and settings. It is not a fresh start.
- **Export training** downloads the saved `.pt` model and, when available, a
  matching `.tests.json` history file. Keep both; a browser may ask permission
  for multiple downloads. Export copies the most recently saved checkpoint,
  which can lag behind a running batch.
- **Import training** lets you select an exported `.pt` file and optionally
  its `.tests.json` at the same time. It replaces the live model after
  confirmation. Stop active training first.

### Parameters page

This is a read-only view of the files and settings belonging to the loaded or
running model. Change settings on **Start**, not here. Opening this page does
not start training.

### Test page

- **Prompt** is the text the model continues. You can edit or replace it.
- **Random training phrase** chooses another short phrase from the training
  portion of the selected text files. The page also tries to fill an empty
  prompt automatically when opened. These are familiar training examples, so
  also try your own unfamiliar prompts when evaluating quality.
- **Generate** asks the model for a continuation. If training is running, the
  server temporarily pauses it for generation and then resumes it. Generation
  may take time on a CPU.
- **Latest test** and **Earlier tests** show shared test history.
- **Save test history** downloads a readable text copy.
- **Print test history** opens a browser print window. Allow pop-ups if needed.

The random-phrase feature was added while a training run was active. It
appears after the service has been restarted with the updated code; do not
restart the service during a run just to get the button.

The service keeps the latest 20 test records. The displayed **Loss** attached
to a test is a snapshot of training loss, **not** a score of the generated
answer. A prompt character absent from the model's vocabulary produces an
error. Generation is random, so repeating a prompt can produce different text.

### Start page

- **File checkboxes** select the `.txt` files for the next run. They are read
  from the computer's texts folder, not uploaded from the phone.
- **Parameter fields** set the model and training options described below.
- **Start training** starts a new model if there is no checkpoint, or continues
  a compatible checkpoint. Changing certain model settings requires replacing
  the old model and confirmation.
- **Start over** requests a new model with fresh weights. It replaces the live
  checkpoint after confirmation. A finished or nearly finished model can
  require typing `YES`.
- **Continue saved model** resumes from the loaded checkpoint using its saved
  files and settings.
- **Export training / Import training** have the same purposes as on the
  Progress page.

## Desktop controls

### Main menu

- **Start New Training** opens the setup screen; opening it alone does not
  discard a model.
- **Continue Training** continues the saved checkpoint with its stored
  settings.
- **Test Generation** opens the generation screen.
- **View Training** opens the current progress screen without starting or
  stopping training.
- **Export Saved Training** saves a copy of the `.pt` checkpoint and an
  adjacent `.tests.json` file to a location you choose.
- **Import Saved Training** replaces the live checkpoint with a chosen `.pt`.
  The desktop app also looks for an adjacent matching `.tests.json`. Stop
  active training first.

The main menu also shows service connectivity and, when available, the
home-network browser address.

### Setup screen

- **Browse** adds one or more text files from the texts folder; you can also
  type a full path within that folder. To remove selected files, highlight
  them in **Selected files** and choose **Unselect Selected**.
- **Start Over** requests a new model. **Start Training** attempts to continue
  a compatible model, or starts a new one when none is saved. Review warnings
  carefully and export your old model first.
- **Export Saved Training / Import Saved Training** manage backups as above.
- **Back** returns to the main menu without starting training.

### Training screen

- **Pause & Test Model** requests a pause and opens a test window once the
  model is ready. In that window, **Generate** produces text; **Back to
  Training** or closing the window resumes training.
- **Stop Training** requests a stop and save, then returns to the menu. The
  background save may still be in progress; wait for confirmation.
- **View Settings** opens a read-only settings view; **Back to Training**
  returns to progress.
- **Export Saved Training / Import Saved Training** manage backups.
- **Back to Menu** leaves training running.
- **Save Test History / Print Test History** save a readable copy or send it
  to the computer's printer. If printing fails, save and print the file
  separately.

The main **Test Generation** screen has **Generate**, **Save Test History**,
**Print Test History**, and **Back to Menu**. The browser's random-phrase
button is not present in the desktop test screen; type a prompt there.

## Training settings

These are starting points, not a guarantee of the best model. Fresh defaults
on this computer are shown; an already loaded model keeps its own values.

| Setting | Fresh default | Meaning and trade-off |
| --- | ---: | --- |
| `d_model` | 128 | Model width. Larger values can learn more but use more memory and time. Must be divisible by `num_heads`. |
| `num_heads` | 4 | Number of attention heads. Must be at least 1 and divide `d_model` evenly. |
| `num_layers` | 2 | Number of transformer blocks. More blocks increase capacity and cost. |
| `dropout` | 0.1 | Training-time regularization, from 0 to 1. More can reduce memorization but may slow learning. |
| `learning_rate` | 0.0003 | Size of optimizer updates. Too high can destabilize learning; too low can be slow. Must be positive. |
| `dim_feedforward` | 512 | Width of the inner layer in each block. Larger uses more time and memory. |
| `batch_size` | 32 | Number of examples per update. Larger uses more memory; speed and learning behavior can change. |
| `seq_len` | 64 | Number of characters presented to predict the next character. Must be positive and no greater than `max_seq`. |
| `max_seq` | 64 | Maximum character context the model can hold. A longer context increases cost. |
| `epochs` | 30 | Maximum passes over the training examples, not a promise that all passes will run. |

Changing `d_model`, `num_heads`, `num_layers`, `dropout`,
`dim_feedforward`, or `max_seq` is treated as a model-setting change requiring
replacement of the saved model. `learning_rate`, `batch_size`, `seq_len`,
and `epochs` can be changed when continuing, subject to valid settings and
the saved model's maximum context. Changing `seq_len` establishes a new
validation baseline.

## Loss, validation, and stopping

For each selected file, the trainer holds out approximately the last 10% for
validation and uses the rest for training. The same character vocabulary is
used for both. Files need enough text for both sides to contain sequences
longer than `seq_len`.

Training loss measures performance on training examples; validation loss
measures prediction on the held-out portion. Both are next-character
cross-entropy losses: lower is generally better for the same data and
settings. They measure prediction, not factual accuracy or whether a
generated answer is useful.

Validation runs before training, every 500 batches, and at the end of an epoch
without repeating a check at the same boundary. The trainer keeps the lowest
observed validation loss and its matching model and optimizer. After five
checks without a meaningful improvement greater than 0.0001, it stops early
and restores the lowest-loss model. It also restores that model at the epoch
limit. Loss can fluctuate, and this rule cannot guarantee the best possible
model.

A manual stop instead saves the current state and retains the best model
information for continuation. Continuing an interrupted epoch starts that
epoch again, rather than at the exact batch.

If you change the selected text contents or sequence length, the validation
baseline is recalculated. Earlier and later loss values may not be comparable.
The history shown on screen can still contain earlier epoch results.

## Continuing and adding material

The service reads the selected files when a run starts. Changes made to files
while it is running are not learned by that run. To add material without
starting from scratch:

1. Let training finish or stop it and wait until it has saved.
2. Export a backup if you want to keep the current checkpoint.
3. Add the material to the existing selected text file or files.
4. Continue the saved model with the same file paths. The trainer checks the
   changed text and creates a new validation baseline; new characters are
   added without changing existing character IDs.

The program does not continue an existing checkpoint with a different
selected file list. To use a different list, export the old model and start
over. After editing data, a higher loss can be normal because the task and
validation material changed.

## Troubleshooting

- **No progress at first:** initial validation can take several minutes on
  CPU. Check the status message and allow it to finish.
- **Training ended before all epochs:** early stopping is expected when
  validation stops improving. Read the message and test the saved model.
- **Cannot reach trainer:** check the systemd service. A phone must be able to
  reach the trainer computer on the same trusted network; use the address
  shown in the desktop app.
- **No files listed:** place UTF-8 `.txt` files in the texts folder and reopen
  the Start page.
- **Text too short:** add more material or use a shorter `seq_len` so both
  training and validation have usable sequences.
- **Different files or settings error:** the saved model does not match the
  requested file list or architecture. Restore the matching choices to
  continue, or export the model and start over.
- **A prompt character is missing:** try characters present in the model's
  training material, or continue training with suitable text containing the
  missing characters.
- **Random phrase button is missing:** wait for active training to finish,
  then restart the service and reload the browser page:

  ```sh
  systemctl --user restart tiny-trainer.service
  ```

- **Need to shut down the service:** first use **Stop and save**, wait for
  confirmation, then run `systemctl --user stop tiny-trainer.service`. Active
  training shutdown has not been fully verified; do not assume closing a
  client stops it.
