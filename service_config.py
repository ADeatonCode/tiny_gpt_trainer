# service_config.py
# This tiny file holds the address of the trainer process.
# The window on this computer and the phone page both use it,
# so they always knock on the same door.

# The window on this computer talks to itself.
# 127.0.0.1 means "me, not the rest of the house."
CLIENT_HOST = "127.0.0.1"

# The port is like a room number on this computer.
PORT = 8765

# The learned weights live in this file.
# It sits next to the program so it is easy to find.
CHECKPOINT_NAME = "checkpoints/tiny_gpt.pt"
