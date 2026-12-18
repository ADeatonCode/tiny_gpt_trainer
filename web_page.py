# web_page.py
# This file builds the phone pages.
# Each link in the bar is its own page.
# The pages ask the trainer process what to show.
# They do not do the learning themselves.

from html import escape
from pathlib import Path

import markdown

# The pages, in the order they appear in the bar.
# The first word is the page name. The second word is the link text.
PAGES = (
    ("progress", "Progress"),
    ("parameters", "Parameters"),
    ("test", "Test"),
    ("start", "Start"),
    ("help", "Help"),
)

HELP_PATH = Path(__file__).with_name("HELP.md")

# The same knobs the window on this computer uses.
# The second item is the number we show before a lesson has started.
# The third item is a short meaning, so a visitor knows what the knob does.
PARAMS = [
    ("d_model",         "How wide each letter's meaning is"),
    ("num_heads",       "How many ways it looks at the letters at once"),
    ("num_layers",      "How many blocks are stacked"),
    ("dropout",         "How much it forgets on purpose while learning"),
    ("learning_rate",   "How big each learning step is"),
    ("dim_feedforward", "How wide the middle of each block is"),
    ("batch_size",      "How many questions it studies at once"),
    ("seq_len",         "How many letters it reads for one question"),
    ("max_seq",         "The longest stretch the model can hold"),
    ("epochs",          "How many times it reads the whole text"),
     # New early-stopping controls
    ("early_stopping",     "1 = stop early when validation stops improving, 0 = always run all epochs"),
    ("val_every_batches",  "How often (in batches) to check validation loss"),
    ("val_patience",       "How many non-improving validation checks before stopping"),
    ("val_min_delta",      "Smallest improvement in validation loss that counts as better"),
]

# Fresh-start defaults (used on the Start page when no training is loaded)
FRESH_DEFAULTS = {
    "d_model": 128,
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0.1,
    "learning_rate": 0.0003,
    "dim_feedforward": 512,
    "batch_size": 32,
    "seq_len": 64,
    "max_seq": 64,
    "epochs": 30,
    # New early-stopping controls
    "early_stopping": 1,          # 1 = on, 0 = off
    "val_every_batches": 500,
    "val_patience": 5,
    "val_min_delta": 0.0001,
}

def page_html(name="progress", lesson=None):
    """Build one page. name picks which section is on the screen."""
    if name not in {item[0] for item in PAGES}:
        name = "progress"
    # The bar is the same on every page. The current page is marked.
    links = []
    for page_name, label in PAGES:
        classes = []
        if page_name == name:
            classes.append("here")
        if page_name == "help":
            classes.append("help-link")
        links.append(f'<a class="{" ".join(classes)}" href="/{page_name}">{label}</a>')
    nav = "\n    ".join(links)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Tiny GPT</title>
  <style>
    /* Simple colors. Big tap targets so a phone can hit the bar. */
    body {{ font-family: Georgia, serif; margin: 0; background: #f6f1e7; color: #222; }}
    nav {{
      position: sticky; top: 0; display: flex; flex-wrap: wrap; gap: 8px;
      background: #fff; border-bottom: 1px solid #ddd; padding: 10px 16px;
    }}
    nav a {{
      text-decoration: none; color: #222; background: #f6f1e7;
      padding: 10px 14px; border-radius: 8px; font-size: 16px;
    }}
    nav a.here {{ background: #2e7d32; color: white; }}
    nav a.help-link {{ margin-left: auto; }}
    main {{ max-width: 720px; margin: 0 auto; padding: 16px; }}
    h1 {{ font-size: 28px; margin-bottom: 4px; }}
    p.note {{ color: #555; }}
    section {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin: 12px 0; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    label {{ display: block; font-size: 14px; margin-top: 8px; }}
    input[type="text"], input[type="number"], textarea {{
      width: 100%; box-sizing: border-box; font-size: 16px; padding: 8px;
    }}
    textarea {{ min-height: 90px; font-family: monospace; }}
    button {{ font-size: 16px; padding: 10px 14px; margin: 6px 6px 0 0; }}
    .go {{ background: #2e7d32; color: white; border: 0; }}
    .stop {{ background: #c62828; color: white; border: 0; }}
    .pause {{ background: #ef6c00; color: white; border: 0; }}
    #message {{ min-height: 1.2em; }}
    #message.message-critical {{ color: #c62828; }}
    #message.message-warning {{ color: #9a7400; }}
    #message.message-progress {{ color: #2e7d32; }}
    #message.message-idle {{ color: #1565c0; }}
    .file {{ display: block; margin: 4px 0; }}
    pre {{ white-space: pre-wrap; background: #f3f3f3; padding: 8px; }}
    .help-content {{ overflow-x: auto; line-height: 1.5; }}
    .help-content table {{ border-collapse: collapse; }}
    .help-content th, .help-content td {{ border: 1px solid #ccc; padding: 6px; text-align: left; vertical-align: top; }}
  </style>
</head>
<body>
<nav>
    {nav}
</nav>
<main>
  <h1>Tiny GPT</h1>
  <p class="note">This page talks to the trainer on the home computer. Closing the page does not stop the lesson.</p>
  <p id="message"></p>
  { _section(name, lesson) }
</main>
<script>
{_script(name)}
</script>
</body>
</html>
"""


def _page_params(lesson):
    """Use loaded settings, or fresh defaults when nothing is loaded."""
    loaded = (lesson or {}).get("params") or {}
    return dict(loaded) if loaded else dict(FRESH_DEFAULTS)


def _section(name, lesson=None):
    """The middle of one page. The other pages are separate links."""
    if name == "help":
        source = HELP_PATH.read_text(encoding="utf-8")
        content = markdown.markdown(escape(source), extensions=["fenced_code", "tables"])
        return f'<section class="help-content">{content}</section>'
    if name == "progress":
        # Times, loss, and the buttons that control the running lesson.
        return """
  <section>
    <h2>Progress</h2>
    <div class="grid">
      <div><label>Phase</label><input id="phase" readonly></div>
      <div><label>Epoch</label><input id="epoch" readonly></div>
      <div><label>Batch</label><input id="batch" readonly></div>
      <div><label>Loss</label><input id="loss" readonly></div>
      <div><label>Val Loss</label><input id="val_loss" readonly></div>
      <div><label>Seconds per batch</label><input id="speed" readonly></div>
      <div><label>Elapsed</label><input id="elapsed" readonly></div>
      <div><label>Epoch time left</label><input id="epoch_eta" readonly></div>
      <div><label>Overall time left</label><input id="overall_eta" readonly></div>
    </div>
    <label>Finished epochs</label>
    <pre id="completed">(none yet)</pre>
    <button class="pause" id="pause">Pause</button>
    <button id="resume">Resume</button>
    <button class="stop" id="stop">Stop and save</button>
    <button id="continue">Continue saved model</button>
    <button id="export">Export training</button>
    <button id="import">Import training</button>
  </section>
"""
    if name == "parameters":
        # The numbers come from the loaded save, including a file just imported.
        loaded = lesson or {}
        params = _page_params(loaded)
        files = loaded.get("files") or []
        rows = []
        for knob, meaning in PARAMS:
            raw = params.get(knob, "")
            shown = "" if raw is None else str(raw)
            rows.append(
                f'<div><label>{escape(knob)}</label>'
                f'<input id="live-{knob}" readonly value="{escape(shown, quote=True)}">'
                f'<p class="note">{escape(meaning)}</p></div>'
            )
        grid = "\n      ".join(rows)
        file_text = "\n".join(str(path) for path in files) if files else "(no files yet)"
        return f"""
  <section>
    <h2>Parameters</h2>
    <p class="note">These are the settings of the training that is loaded, including a file you just imported.</p>
    <label>Text files</label>
    <pre id="run-files">{escape(file_text)}</pre>
    <div class="grid">
      {grid}
    </div>
  </section>
"""
    if name == "test":
        return """
  <section>
    <h2>Test the model</h2>
    <p class="note">Every screen shows the same tests, including a screen that opens later.</p>
    <label>Prompt</label>
    <input id="prompt" type="text" placeholder="Type a prompt or choose a random phrase">
    <button id="random-prompt">Random training phrase</button>
    <button id="generate">Generate</button>
    <label>Latest test</label>
    <pre id="latest">(no test yet)</pre>
    <label>Earlier tests</label>
    <pre id="tests">(no tests yet)</pre>
    <button id="save-tests">Save test history</button>
    <button id="print-tests">Print test history</button>
  </section>
"""

    # Use the currently loaded training parameters if they exist,
    # otherwise fall back to a clean set of fresh-start defaults.
    

    boxes = []
    live_params = _page_params(lesson)

    for knob, meaning in PARAMS:
        step = "any" if knob in ("dropout", "learning_rate") else "1"
        raw = live_params.get(knob, "")
        # Number boxes need 0 or 1, not Python True or False text.
        if raw is None:
            value = ""
        elif raw is True:
            value = "1"
        elif raw is False:
            value = "0"
        else:
            value = str(raw)
        boxes.append(
            f'<div><label>{escape(knob)}</label>'
            f'<input id="param-{knob}" type="number" '
            f'value="{escape(value, quote=True)}" step="{step}">'
            f'<p class="note">{escape(meaning)}</p></div>'
        )

    grid = "\n      ".join(boxes)

    return f"""
  <section>
    <h2>Start a lesson</h2>
    <p class="note">Start training continues a compatible saved lesson or starts fresh if none is saved. Start over discards saved weights; Continue saved model resumes with its saved files and settings.</p>
    <div id="files"></div>
    <div class="grid">
      {grid}
    </div>
    <button class="go" id="start">Start training</button>
    <button id="start-over">Start over</button>
    <button id="continue">Continue saved model</button>
    <button id="export">Export training</button>
    <button id="import">Import training</button>
  </section>
"""

def _script(name):
    """The page's small program. It only wires the buttons that this page has."""
    # The page name is baked in so each page knows who it is.
    return """
// The knobs, in the same order as the window.
const PARAMS = [""" + ", ".join(f'"{knob}"' for knob, _meaning in PARAMS) + """];
const message = document.getElementById("message");

let holdNote = false;
function say(text, hold, tone) {
  // A click's note stays. The once-a-second refresh must not wipe it.
  holdNote = hold === true;
  if (message) {
    message.textContent = text || "";
    message.className = "message-" + (tone || "progress");
  }
}

function statusMessageTone(status) {
  if (status.error || status.phase === "error") return "critical";
  const messageText = (status.message || "").toLowerCase();
  if (status.phase === "paused" || messageText.startsWith("pausing") ||
      messageText.startsWith("stopping")) return "warning";
  if (status.running || status.phase === "finished") return "progress";
  return "idle";
}

function setValue(id, value) {
  // Fill a box only if this page has that box.
  const box = document.getElementById(id);
  if (box) box.value = value;
}

function setText(id, value) {
  const box = document.getElementById(id);
  if (box) box.textContent = value;
}

function readParams() {
  // Read the number boxes on the Start page.
  const params = {};
  for (const name of PARAMS) {
    const box = document.getElementById("param-" + name);
    if (box) params[name] = box.value;
  }
  return params;
}

function chosenFiles() {
  const paths = [];
  for (const box of document.querySelectorAll(".file-check")) {
    if (box.checked) paths.push(box.value);
  }
  return paths;
}

async function callTrainer(path, payload) {
  // POST asks the trainer to do something.
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload || {})
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "The trainer said no.");
  return body;
}

let latestStatus = {};
function paint(status) {
  // Copy the progress sheet into whichever boxes this page has.
  latestStatus = status || {};
  setValue("phase", status.phase || "");
  const total = status.total_epochs || 0;
  setValue("epoch", total ? (status.epoch + "/" + total) : "");
  setValue("batch", total ? ((status.batch || 0) + "/" + (status.total_batches || 0)) : "");
  setValue("loss", total ? Number(status.loss || 0).toFixed(4) : "");
  setValue("val_loss", (status.val_loss !== undefined && status.val_loss !== null) ? Number(status.val_loss).toFixed(4) : "");
  setValue("speed", total ? Number(status.speed || 0).toFixed(2) : "");
  setValue("elapsed", status.elapsed_str || "");
  setValue("epoch_eta", status.epoch_eta_str || "");
  setValue("overall_eta", status.overall_eta_str || "");
  const lines = status.completed_lines || [];
  setText("completed", lines.length ? lines.join("\\n") : "(none yet)");

  function showTest(item) {\n    let text = "Prompt: " + (item.prompt || "");\n    if (item.loss !== undefined && item.loss !== null) {\n      text += "\\nLoss " + Number(item.loss).toFixed(4);\n    }\n    text += "\\n" + (item.result || "");\n    return text;\n  }\n  const tests = status.tests || [];\n  const newest = tests.length ? tests[tests.length - 1] : null;\n  setText("latest", newest ? showTest(newest) : "(no test yet)");\n  const earlier = tests.slice(0, -1).reverse();\n  if (!earlier.length) setText("tests", tests.length ? "(this is the only test)" : "(no tests yet)");\n  else setText("tests", earlier.map(showTest).join("\\n\\n"));\n\n  const files = status.files || [];
  setText("run-files", files.length ? files.join("\\n") : "(no files yet)");
  const params = status.params || {};
  for (const name of PARAMS) {
    const value = params[name];
    setValue("live-" + name, value === undefined || value === null ? "" : String(value));
  }

  // The test page keeps its own note. Progress notes must not wipe "Asking the model...".
  if (!holdNote && !document.getElementById("generate")) {
    if (status.message) say(status.message, false, statusMessageTone(status));
    else if (status.error) say(status.error, false, "critical");
  }
}

async function refresh() {
  // Ask for a new progress sheet about once a second.
  try {
    const response = await fetch("/status");
    paint(await response.json());
  } catch (error) {
    say("Cannot reach the trainer. " + error.message, true, "critical");
  }
}

async function loadFiles() {
  // The phone cannot browse this computer's whole disk.
  const host = document.getElementById("files");
  if (!host) return;
  const response = await fetch("/texts");
  const body = await response.json();
  let saved = [];
  try {
    const picture = await (await fetch("/status")).json();
    saved = picture.files || [];
  } catch (error) {
    saved = [];
  }
  host.textContent = "";
  const files = body.files || [];
  if (!files.length) {
    host.textContent = "No text files were found in the texts folder.";
    return;
  }
  for (const file of files) {
    const row = document.createElement("label");
    row.className = "file";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.className = "file-check";
    box.value = file.path;
    box.checked = saved.some(function (item) {
      const name = file.name || file.path.split("/").pop();
      return item === file.path || item.split("/").pop() === name;
    });
    row.appendChild(box);
    row.appendChild(document.createTextNode(" " + (file.label || file.name)));
    host.appendChild(row);
  }
}

function onClick(id, action) {
  // Skip buttons that belong to a different page.
  const button = document.getElementById(id);
  if (!button) return;
  button.onclick = action;
}

onClick("pause", async () => {
  try { await callTrainer("/pause"); say("Pausing after the current batch...", true, "warning"); }
  catch (error) { say(error.message, true, "critical"); }
});
onClick("resume", async () => {
  try { await callTrainer("/resume"); say("Resuming training..."); }
  catch (error) { say(error.message, true, "critical"); }
});
onClick("stop", async () => {
  try { await callTrainer("/stop"); say("Stopping and saving...", true, "warning"); }
  catch (error) { say(error.message, true, "critical"); }
});
async function randomPrompt(onlyIfEmpty) {
  const prompt = document.getElementById("prompt");
  if (!prompt) return;
  try {
    const result = await callTrainer("/random-prompt");
    if (!onlyIfEmpty || !prompt.value) prompt.value = result.prompt;
  } catch (error) {
    say("Could not choose a random prompt: " + error.message, true, "critical");
  }
}
onClick("random-prompt", () => randomPrompt(false));
onClick("continue", async () => {
  try { await callTrainer("/restart"); say("Continuing from the save file..."); }
  catch (error) { say(error.message, true, "critical"); }
});
onClick("generate", async () => {
  const prompt = document.getElementById("prompt").value;
  if (!prompt) { say("Type a prompt first.", true, "warning"); return; }
  say("Asking the model...");
  try {
    await callTrainer("/test", {prompt: prompt, max_new_tokens: 80});
    say("Test saved. Every screen can see it.");
    refresh();
  } catch (error) { say(error.message, true, "critical"); }
});
onClick("start", async () => { await begin(false); });
function testLines(tests) {
  if (!tests || !tests.length) return "No tests yet.";
  const gap = String.fromCharCode(10);
  const blocks = [];
  tests.forEach((item, index) => {
    const rows = ["Test " + (index + 1), "Prompt: " + (item.prompt || "")];
    if (item.loss !== undefined && item.loss !== null) rows.push("Loss " + Number(item.loss).toFixed(4));
    rows.push(item.result || "");
    blocks.push(rows.join(gap));
  });
  return blocks.join(gap + gap);
}
onClick("save-tests", () => {
  const tests = (latestStatus && latestStatus.tests) || [];
  const blob = new Blob([testLines(tests)], {type: "text/plain"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "test_history.txt";
  link.click();
  say("Saved the test history as a text file.", true, "progress");
});
onClick("print-tests", () => {
  const tests = (latestStatus && latestStatus.tests) || [];
  const page = window.open("", "_blank");
  if (!page) {
    say("The browser blocked the print window.", true, "warning");
    return;
  }
  page.document.write("<pre></pre>");
  page.document.querySelector("pre").textContent = testLines(tests);
  page.document.close();
  page.focus();
  page.print();
});
onClick("import", async () => {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".pt,.json,application/json,application/octet-stream";
  input.multiple = true;
  input.onchange = async () => {
    const chosen = Array.from(input.files || []);
    const file = chosen.find((item) => item.name.toLowerCase().endsWith(".pt"));
    const historyFile = chosen.find((item) => item.name.toLowerCase().endsWith(".tests.json"));
    if (!file) {
      say("Choose the .pt file. Select its .tests.json too if you want the tests.", true, "warning");
      return;
    }
    if (!latestStatus || latestStatus.phase === undefined) {
      try { latestStatus = await (await fetch("/status")).json(); } catch (error) {}
    }
    const picture = latestStatus || {};
    let confirmReplace = false;
    let confirmText = "";
    if (picture.running) { say("Training is running. Stop it before importing.", true, "warning"); return; }
    if (picture.has_checkpoint) {
      const ok = window.confirm("Importing replaces the training that is loaded now. Do you wish to continue?");
      if (!ok) { say("The saved model was kept.", true, "warning"); return; }
      confirmReplace = true;
      const risk = lessonRisk(picture);
      if (risk === "finished" || risk === "near") {
        const typed = window.prompt("This model is finished or nearly finished. Type YES to replace it with the imported training.");
        if ((typed || "").trim().toUpperCase() !== "YES") { say("The saved model was kept.", true, "warning"); return; }
        confirmText = "YES";
      }
    }
    try {
      const response = await fetch("/import", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Confirm-Replace": confirmReplace ? "1" : "0",
          "X-Confirm-Text": confirmText
        },
        body: file
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error || "Could not import the training file.");
      if (historyFile) {
        const history = JSON.parse(await historyFile.text());
        const items = Array.isArray(history) ? history : (history.tests || []);
        await callTrainer("/tests-import", {tests: items});
      }
      window.location.href = "/parameters";
    } catch (error) { say(error.message, true, "critical"); }
  };
  input.click();
});
onClick("export", async () => {
  try {
    const response = await fetch("/export");
    if (!response.ok) {
      let reason = "Could not export the training file.";
      try { reason = (await response.json()).error || reason; } catch (ignore) {}
      say(reason, true, "critical");
      return;
    }
    const blob = await response.blob();
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    const match = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") || "");
    link.download = match ? match[1] : "tiny_gpt.pt";
    link.click();
    const history = await fetch("/tests-file");
    if (history.ok) {
      const historyBlob = await history.blob();
      const historyLink = document.createElement("a");
      historyLink.href = URL.createObjectURL(historyBlob);
      const ptName = match ? match[1] : "tiny_gpt.pt";
      historyLink.download = ptName.replace(/[.]pt$/i, ".tests.json");
      historyLink.click();
    }
    if (history.ok) {
      say("Exported the training file and its test history. Keep both files together.", true, "progress");
    } else {
      say("Exported the training file. The test history was not included.", true, "warning");
    }
  } catch (error) { say(error.message, true, "critical"); }
});
onClick("start-over", async () => {
  // Start over throws away the old lesson once the new one saves.
  if (!window.confirm("Start over and ignore the saved model?")) return;
  await begin(true);
});

function matrixChanged(status) {
  if (!status || !status.has_checkpoint) return false;
  const saved = status.params || {};
  const chosen = readParams();
  const keys = ["d_model", "num_heads", "num_layers", "dropout", "dim_feedforward", "max_seq"];
  return keys.some(function (key) {
    const left = Number(saved[key]);
    const right = Number(chosen[key]);
    if (Number.isNaN(left) || Number.isNaN(right)) return String(saved[key]) !== String(chosen[key]);
    return Math.abs(left - right) > 1e-9;
  });
}
function lessonRisk(status) {
  const epochs = Number(status.total_epochs || 0);
  const done = Number(status.epoch || 0);
  if (status.phase === "finished" || (epochs && done >= epochs)) return "finished";
  if (epochs && (done >= Math.max(1, epochs - 1) || done / epochs >= 0.75)) return "near";
  return "";
}
async function begin(fresh) {
  const files = chosenFiles();
  if (!files.length) { say("Pick at least one text file.", true, "warning"); return; }
  if (!latestStatus || latestStatus.phase === undefined) {
    try { latestStatus = await (await fetch("/status")).json(); } catch (error) {}
  }
  const picture = latestStatus || {};
  const changed = matrixChanged(picture);
  const risk = lessonRisk(picture);
  let confirmReplace = false;
  let confirmText = "";
  if (!fresh && changed && picture.has_checkpoint) {
    const ok = window.confirm("Parameters have changed. If you continue the old training will be lost and the new training will start from scratch. Do you wish to continue?");
    if (!ok) { say("The saved model was kept.", true, "warning"); return; }
    confirmReplace = true;
    if (risk === "finished" || risk === "near") {
      const epoch = picture.epoch || 0;
      const total = picture.total_epochs || 0;
      const detail = risk === "finished"
        ? "This model has finished " + epoch + " of " + total + " epochs. Replacing it cannot be undone."
        : "This model is on epoch " + epoch + " of " + total + ", nearly finished. Replacing it cannot be undone.";
      const typed = window.prompt("Type YES in this box and press OK. " + detail + " The new training starts after that.");
      if ((typed || "").trim().toUpperCase() !== "YES") { say("The saved model was kept.", true, "warning"); return; }
      confirmText = "YES";
    }
  }
  if (fresh && picture.has_checkpoint) {
    confirmReplace = true;
    if (risk === "finished" || risk === "near") {
      const typed = window.prompt("This model is finished or nearly finished. Type YES to throw this training away.");
      if ((typed || "").trim().toUpperCase() !== "YES") { say("The saved model was kept.", true, "warning"); return; }
      confirmText = "YES";
    }
  }
  try {
    await callTrainer("/start", {
      files: files,
      params: readParams(),
      fresh: fresh,
      confirm_replace: confirmReplace,
      confirm_text: confirmText
    });
    say(fresh ? "Starting over..." : "Training is starting...");
    // The progress page is where the times and the loss show up.
    window.location.href = "/progress";
  } catch (error) { say(error.message, true, "critical"); }
}

loadFiles();
randomPrompt(true);
refresh();
setInterval(refresh, 1000);
"""
