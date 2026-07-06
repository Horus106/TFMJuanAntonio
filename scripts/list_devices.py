"""
Lista dispositivos DepthAI / OAK disponibles y muestra información básica.
"""
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import depthai as dai
from utils.logger import get_logger


def main():
    logger = get_logger('list_devices')
    devices = dai.Device.getAllAvailableDevices()
    if not devices:
        logger.info('No se detectaron dispositivos DepthAI/OAK en el sistema.')
        return
    logger.info(f'Se detectaron {len(devices)} dispositivo(s):')
    for i, d in enumerate(devices):
        try:
            if hasattr(d, 'getMxId') and callable(d.getMxId):
                mxid = d.getMxId()
            else:
                mxid = getattr(d, 'mxId', None) or getattr(d, 'mxid', None) or getattr(d, 'uri', None)
        except Exception:
            mxid = None
        logger.info(f"[{i}] uri: {mxid} - state: {getattr(d, 'state', None)} - info: {repr(d)}")


if __name__ == '__main__':
    main()
