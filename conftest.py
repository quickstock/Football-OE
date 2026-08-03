"""Pytest configuration for Football OE project."""
import sys
from pathlib import Path

# Add repo root to path so imports like 'from data import config' work
repo_root = Path(__file__).parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
