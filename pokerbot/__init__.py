"""A heads-up no-limit hold'em bot that plays a near-GTO strategy in simulation."""

import os
from importlib.util import find_spec

# Every worker process does small sums, so extra threads in each only get in the way. This must
# be set before numpy is loaded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

if any(find_spec(name) is None for name in ("eval7", "numpy", "orjson")):
    raise SystemExit("Some libraries are missing. In the DynamicPokerBot folder, run "
                     "`source .venv/bin/activate` and try again. Every new terminal window needs "
                     "that. If it does not help, run `pip install -e .`")
