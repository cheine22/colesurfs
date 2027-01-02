"""CSC2 — the forecast-cycle job's entry point.

`com.colesurfs.csc2-eval` runs `python -m csc2.eval_live`, as it has since
it scored the first CSC2 models once a day. The job now runs a whole forecast
cycle (ingest, forecast, publish, re-score the kept forecasts): that is
csc2.cycle. This module keeps the command line the launchd job and the
watchdog already know.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from csc2.cycle import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
