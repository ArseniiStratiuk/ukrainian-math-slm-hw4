"""Project paths shared by all scripts.

ROOT is the repository root, or the folder in the HW4_ROOT environment variable if it is set.
Importing this module also puts every src/ subfolder on sys.path, so scripts can import each other by name
(for example "from score import canon").
"""

import glob
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("HW4_ROOT", os.path.dirname(SRC))

for folder in sorted(glob.glob(os.path.join(SRC, "*"))):
    if os.path.isdir(folder) and folder not in sys.path:
        sys.path.append(folder)


def src_file(rel_path):
    """Map a flat name like 'src/score.py' (as used inside the Kaggle bundles) to its file in src/<subfolder>/."""
    name = os.path.basename(rel_path)
    if not rel_path.startswith("src/"):
        return os.path.join(ROOT, rel_path)
    if name == "config.py":
        return os.path.join(SRC, name)
    matches = glob.glob(os.path.join(SRC, "*", name))
    if not matches:
        raise FileNotFoundError(rel_path)
    return matches[0]
