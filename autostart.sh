#!/bin/bash
# Start only the server. Training is started explicitly from an interface.
set -e
cd /mnt/LLM/projects/tkinter_tiny_gpt
exec /usr/bin/python3 -u /mnt/LLM/projects/tkinter_tiny_gpt/server.py
