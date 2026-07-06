import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import depthai as dai
print('depthai version:', getattr(dai, '__version__', 'unknown'))
print('Pipeline dir:')
print([n for n in dir(dai.Pipeline) if any(k in n.lower() for k in ('camera','color','mono'))])
print('\nTop-level functions/classes containing "Camera":')
print([n for n in dir(dai) if 'Camera' in n or 'camera' in n])
