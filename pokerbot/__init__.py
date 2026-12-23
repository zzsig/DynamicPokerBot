"""A heads-up no-limit hold'em bot that plays a near-GTO strategy in simulation."""

import os

# Every worker process does small sums, so extra threads in each only get in the way. This must
# be set before numpy is loaded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
