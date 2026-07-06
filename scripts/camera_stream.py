"""
Script funcional para detectar cámara Luxonis/OAK, abrir stream RGB y mostrar vídeo en tiempo real con FPS.
"""
import argparse
import os
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import depthai as dai
from utils.io import load_config
from utils.logger import get_logger
from utils.benchmark import FPSCounter


def build_pipeline(width: int, height: int, fps: int):
    pipeline = dai.Pipeline()
    cam = pipeline.createColorCamera()
    cam.setPreviewSize(width, height)
    cam.setInterleaved(False)
    cam.setFps(fps)

    xout = pipeline.createXLinkOut()
    xout.setStreamName('rgb')
    cam.preview.link(xout.input)
    return pipeline


def main():
    parser = argparse.ArgumentParser(description='Stream RGB desde OAK/DepthAI')
    parser.add_argument('--config', default='configs/config.yaml', help='Ruta al config YAML')
    parser.add_argument('--frames', type=int, default=0, help='Número de frames a procesar antes de cerrar (0 = infinito)')
    parser.add_argument('--headless', action='store_true', help='No mostrar ventana de OpenCV')
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    cfg = load_config(str(config_path))
    cam_cfg = cfg.get('camera', {})
    width = int(cam_cfg.get('preview_width', 640))
    height = int(cam_cfg.get('preview_height', 480))
    fps = int(cam_cfg.get('fps', 30))

    logger = get_logger('camera_stream', logfile=cfg.get('logging', {}).get('file'), level=cfg.get('logging', {}).get('level', 'INFO'))

    pipeline = build_pipeline(width, height, fps)
    try:
        devices = dai.Device.getAllAvailableDevices()
        if not devices:
            logger.error('No se detectaron dispositivos DepthAI/OAK. Verifica conexión USB y alimentación.')
            return
        logger.info(f'Detectados {len(devices)} dispositivo(s) DepthAI/OAK.')

        with dai.Device(pipeline) as device:
            q = device.getOutputQueue(name='rgb', maxSize=4, blocking=False)
            fps_counter = FPSCounter()
            window_name = 'OAK RGB Stream'
            if not args.headless:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

            logger.info('Iniciando stream. Presiona Q o ESC para salir.')
            frame_count = 0
            while True:
                if args.frames and frame_count >= args.frames:
                    logger.info('Frames de prueba completados.')
                    break

                in_rgb = q.tryGet()
                if in_rgb is None:
                    time.sleep(0.01)
                    continue

                frame = in_rgb.getCvFrame()
                fps_value = fps_counter.tick()
                if fps_value:
                    cv2.putText(frame, f'FPS: {fps_value:.1f}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                frame_count += 1

                if not args.headless:
                    cv2.imshow(window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:
                        break

            if not args.headless:
                cv2.destroyAllWindows()

    except Exception as exc:
        logger.error(f'Error al iniciar dispositivo DepthAI/OAK: {exc}')
    finally:
        logger.info('Cerrando pipeline de cámara.')


if __name__ == '__main__':
    main()
