import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
# tests must not write into the real log
os.environ["LOG_PATH"] = os.path.join(tempfile.mkdtemp(), "requests.jsonl")
