# client.py
# This file is the phone call between the window and the trainer.
# The window does not train by itself anymore.
# It asks the trainer process to start, stop, test, and report progress.

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

from service_config import CLIENT_HOST, PORT

# The window always calls this computer, even if a phone uses another address.
# The full address looks like http://127.0.0.1:8765
BASE_URL = f"http://{CLIENT_HOST}:{PORT}"

# Where the process writes its notes if something goes wrong.
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trainer_process.log")


def _request(method, path, payload=None, timeout=10):
    """Send one message to the trainer and return its answer.

    method is "GET" when we only want to look.
    method is "POST" when we want the trainer to do something.
    """
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        # The trainer answered, but it said no. Read the reason.
        detail = error.read().decode("utf-8", errors="replace")
        try:
            message = json.loads(detail).get("error") or detail
        except json.JSONDecodeError:
            message = detail or str(error)
        raise RuntimeError(message) from error
    except urllib.error.URLError as error:
        raise ConnectionError("The trainer process is not answering.") from error

    if not body:
        return {}
    return json.loads(body)


def status():
    """Ask the trainer how the lesson is going right now."""
    return _request("GET", "/status", timeout=2)

def start_training(files, params, fresh=False, confirm_replace=False, confirm_text=""):
    """Tell the trainer to learn.
    fresh=False means "keep going from the save file if there is one."
    fresh=True means "forget the save file and start from zero."
    """

    # === Clear test history when starting a brand-new model ===
    try:
        picture = status()
    except Exception:
        picture = {}

    def _numbers_differ(a, b):
        try:
            return abs(float(a) - float(b)) > 1e-9
        except (TypeError, ValueError):
            return str(a) != str(b)

    saved = picture.get("params") or {}
    keys = ("d_model", "num_heads", "num_layers", "dim_feedforward", "max_seq")
    shape_changed = any(_numbers_differ(saved.get(k), params.get(k)) for k in keys)

    if fresh or shape_changed or not picture.get("has_checkpoint"):
        replace_tests([])                    # clear in-memory list
        try:
            os.makedirs("checkpoints", exist_ok=True)
            with open("checkpoints/tiny_gpt.tests.json", "w", encoding="utf-8") as f:
                json.dump({"tests": []}, f)
        except Exception:
            pass

    return _request("POST", "/start", {
        "files": files,
        "params": params,
        "fresh": fresh,
        "confirm_replace": confirm_replace,
        "confirm_text": confirm_text,
    }, timeout=30)

    for knob, meaning in PARAMS:
        step = "any" if knob in ("dropout", "learning_rate", "val_min_delta") else "1"
        value = live_params.get(knob, dict(PARAMS).get(knob, ""))          # live value if it exists, else blank
        boxes.append(
            f'<div><label>{knob}</label>'
            f'<input id="param-{knob}" type="number" value="{value}" step="{step}">'
            f'<p class="note">{meaning}</p></div>'
        )

def import_training(data, confirm_replace=False, confirm_text=""):
    """Send an exported training file and make it the live save."""
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Confirm-Replace": "1" if confirm_replace else "0",
        "X-Confirm-Text": confirm_text or "",
    }
    request = urllib.request.Request(
        BASE_URL + "/import",
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        try:
            message = json.loads(detail).get("error") or detail
        except json.JSONDecodeError:
            message = detail or str(error)
        raise RuntimeError(message) from error
    except urllib.error.URLError as error:
        raise ConnectionError("The trainer process is not answering.") from error
    return json.loads(body) if body else {}


def replace_tests(tests):
    """Load a test history that arrived with a training file."""
    return _request("POST", "/tests-import", {"tests": tests or []}, timeout=30)


def stop_training():
    """Tell the trainer to stop and save what it has learned."""
    return _request("POST", "/stop", {}, timeout=10)


def restart_training():
    """Tell the trainer to open the save file and keep learning."""
    return _request("POST", "/restart", {}, timeout=30)


def pause_training():
    """Ask the trainer to pause after the batch it is on."""
    return _request("POST", "/pause", {}, timeout=10)


def resume_training():
    """Tell a paused trainer to keep learning."""
    return _request("POST", "/resume", {}, timeout=10)


def test_model(prompt, max_new_tokens=80):
    """Ask the model to write text from a starting prompt."""
    answer = _request("POST", "/test", {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
    }, timeout=120)
    return answer.get("result", "")


def server_is_up():
    """True if the trainer process is awake and answering."""
    try:
        status()
        return True
    except (ConnectionError, TimeoutError, OSError):
        return False



def ensure_server():
    """Check the independently managed service; never launch another server."""
    if server_is_up():
        return

    raise ConnectionError(
        "The trainer server is not answering. Start it with:\n"
        "systemctl --user start tiny-trainer.service"
    )
