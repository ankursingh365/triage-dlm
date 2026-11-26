#!/usr/bin/env python3
"""
Step T8, LOCK 3 alone: does today's container reproduce the pilot?
==================================================================

    modal run --detach modal_app.py::run --script stepT8_lock3.py

`modal_app.py::run` starts a script without arguments, so this file exists only to
run `stepT8_generate.py --lock3` on Modal (T8.D7, approved by Ankur 2026-11-16).
It needs only the pilot's files, not v1.0: 24 pilot items per model are generated
again in memory and compared with T6b's trajectories bit for bit, and 3 of them are
generated twice to tell a changed container from a nondeterministic one. It writes
nothing but its report (outputs/stepT8_lock3.txt) and one line of the run log
(data/techqa/t8/t8_runs.jsonl). A100, about 10 minutes, well under $1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stepT8_generate as t8  # noqa: E402


def main() -> int:
    if not t8.on_modal():
        print("Nothing done. LOCK 3 runs on Modal, on the pilot's files:")
        print("    modal run --detach modal_app.py::run --script stepT8_lock3.py")
        print("On the laptop: python scripts\\stepT8_generate.py --check")
        return 2
    return t8.main(["--lock3"])


if __name__ == "__main__":
    sys.exit(main())
