"""
Inferencia YOLO en OAK (MyriadX) usando un .blob OpenVINO.
Uso: python edge/infer_oak.py --blob models/your_model.blob

El script es modular y lee parámetros desde configs/config.yaml.
"""
import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import depthai as dai
from utils.io import load_config, load_labels
from utils.logger import get_logger
from utils.benchmark import FPSCounter
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None
import concurrent.futures
import time


def _build_anchor_masks(masks):
    if isinstance(masks, dict):
        return masks
    if isinstance(masks, list):
        # DepthAI expects a dict mapping output names to mask indices.
        # Common YOLOv5 outputs for 640x640 are side8400, side2100, side525.
        if len(masks) == 3:
            return {
                'side8400': masks[0],
                'side2100': masks[1],
                'side525': masks[2],
            }
    raise ValueError('Invalid anchor masks format; expected dict or list of 3 lists.')


def build_pipeline(blob_path: str, cfg: dict, preview_size=(640,480)):
    pipeline = dai.Pipeline()
    cam = pipeline.createColorCamera()
    cam.setPreviewSize(cfg['camera']['preview_width'], cfg['camera']['preview_height'])
    cam.setInterleaved(False)
    cam.setFps(cfg.get('camera', {}).get('fps', 30))

    manip = pipeline.createImageManip()
    manip.initialConfig.setResize(preview_size[0], preview_size[1])
    manip.initialConfig.setKeepAspectRatio(False)
    manip.setMaxOutputFrameSize(preview_size[0] * preview_size[1] * 3)
    try:
        manip.setNumFramesPool(4)
    except Exception:
        pass
    cam.preview.link(manip.inputImage)

    # Usar por defecto el nodo NeuralNetwork genérico para evitar fallos con blobs
    # que no sean compatibles con YoloDetectionNetwork. Si necesitas ejecutar el
    # nodo YOLO específico, modifica manualmente este código.
    nn = pipeline.createNeuralNetwork()
    nn.setBlobPath(blob_path)
    manip.out.link(nn.input)
    xout = pipeline.createXLinkOut()
    xout.setStreamName('nn')
    nn.out.link(xout.input)

    xout_rgb = pipeline.createXLinkOut()
    xout_rgb.setStreamName('rgb')
    manip.out.link(xout_rgb.input)

    return pipeline


def draw_detections(frame, detections, labels=None):
    h, w = frame.shape[:2]
    for det in detections:
        # DepthAI YoloDetectionNetwork detections: x_min, y_min, x_max, y_max are normalized (0..1)
        x1 = int(det.xmin * w)
        y1 = int(det.ymin * h)
        x2 = int(det.xmax * w)
        y2 = int(det.ymax * h)
        cls = int(det.label)
        conf = det.confidence
        label = labels[cls] if labels and cls < len(labels) else str(cls)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 200, 255), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--blob', type=str, default=None, help='Ruta al .blob OpenVINO para MyriadX')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Ruta al config YAML')
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    cfg = load_config(str(config_path))
    if args.blob:
        blob_path = args.blob
    else:
        blob_path = cfg.get('model', {}).get('blob_path')

    if blob_path:
        blob_path = Path(blob_path)
        if not blob_path.is_absolute():
            blob_path = PROJECT_ROOT / blob_path
        blob_path = str(blob_path)

    labels = []
    labels_path = cfg.get('model', {}).get('labels_path')
    if labels_path:
        labels_path = Path(labels_path)
        if not labels_path.is_absolute():
            labels_path = PROJECT_ROOT / labels_path
        labels = load_labels(str(labels_path))

    logger = get_logger('infer_oak', logfile=cfg.get('logging', {}).get('file'), level=cfg.get('logging', {}).get('level', 'INFO'))

    model_input_width = cfg.get('model', {}).get('input_width')
    model_input_height = cfg.get('model', {}).get('input_height')
    if model_input_width and model_input_height:
        preview_size = (int(model_input_width), int(model_input_height))
    else:
        preview_size = (cfg['camera']['preview_width'], cfg['camera']['preview_height'])
        if cfg.get('model', {}).get('net_type', 'yolo') == 'yolo':
            logger.warning('El modelo YOLO suele exigir 640x640; configure input_width/input_height en configs/config.yaml para evitar desajustes.')

    logger.info(f'Usando preview_size={preview_size} para inferencia.')

    perf_cfg = cfg.get('performance', {})
    frame_skip = int(perf_cfg.get('frame_skip', 1))
    async_cpu = bool(perf_cfg.get('async_cpu_fallback', True))
    show_display = bool(perf_cfg.get('display', True))

    if not blob_path:
        logger.error('No se proporcionó blob path. Edita configs/config.yaml o pasa --blob')
        return

    pipeline = build_pipeline(blob_path, cfg, preview_size=preview_size)

    # Prepare optional CPU model for host-side fallback
    cpu_model = None
    if YOLO is not None:
        pt_path = cfg.get('model', {}).get('pt_path', 'yolo11n.pt')
        try:
            cpu_model = YOLO(pt_path)
            cpu_model.to('cpu')
            logger.info(f'Loaded CPU YOLO model from {pt_path} for fallback.')
        except Exception:
            logger.warning('Could not load CPU YOLO model for fallback.')

    with dai.Device(pipeline) as device:
        q_rgb = device.getOutputQueue(name='rgb', maxSize=4, blocking=False)
        # detections queue (yolo) o generic NN queue
        q_det = None
        q_nn = None
        try:
            q_det = device.getOutputQueue(name='detections', maxSize=4, blocking=False)
        except Exception:
            q_det = None
        try:
            q_nn = device.getOutputQueue(name='nn', maxSize=4, blocking=False)
        except Exception:
            q_nn = None
        # Async executor for CPU fallback inference
        executor = None
        cpu_future = None
        if cpu_model is not None and async_cpu:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        cv2.namedWindow('OAK Infer', cv2.WINDOW_NORMAL)
        fps = FPSCounter()
        logger.info('Iniciando inferencia en OAK...')

        frame_idx = 0
        last_frame = None
        while True:
            in_rgb = q_rgb.tryGet()
            if in_rgb is None:
                # if no new frame, let other ops run
                time.sleep(0.001)
                # still check for CPU future completion to draw results
                frame_idx += 1
                continue
            frame = in_rgb.getCvFrame()
            last_frame = frame
            frame_idx += 1
            # Skip processing to increase throughput
            if frame_skip > 1 and (frame_idx % frame_skip) != 0:
                # display occasionally
                if show_display:
                    cv2.imshow('OAK Infer', frame)
                    if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                        break
                continue
            if q_det:
                det_packet = q_det.tryGet()
                if det_packet is not None:
                    detections = det_packet.detections
                    draw_detections(frame, detections, labels)
            elif q_nn:
                # Fallback: if CPU model available, run it on the frame (async) to avoid blocking main loop
                nn_packet = q_nn.tryGet()
                if nn_packet is not None:
                    if cpu_model is not None and executor is not None:
                        # submit CPU inference if none running
                        if cpu_future is None or cpu_future.done():
                            rgb_for_cpu = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            cpu_future = executor.submit(lambda img: cpu_model(img, conf=cfg.get('model', {}).get('confidence_threshold', 0.4)), rgb_for_cpu)
                        # draw previous CPU result if ready
                        if cpu_future is not None and cpu_future.done():
                            try:
                                results = cpu_future.result()
                                for r in results:
                                    if r.boxes is None:
                                        continue
                                    for box in r.boxes:
                                        cls_id = int(box.cls[0])
                                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                                        conf = float(box.conf[0])
                                        label = labels[cls_id] if labels and cls_id < len(labels) else str(cls_id)
                                        cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 200, 255), 2)
                                        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                            except Exception:
                                logger.exception('Error obteniendo resultado CPU future')
                    else:
                        try:
                            # visualize raw NN output as statistics
                            if hasattr(nn_packet, 'getFirstLayerFp16'):
                                vals = nn_packet.getFirstLayerFp16()
                                import numpy as _np
                                arr = _np.array(vals, dtype=_np.float32)
                            else:
                                arr = nn_packet.getData()
                            txt = f'NN out len={getattr(arr, "size", len(arr))} '
                            cv2.putText(frame, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                        except Exception:
                            logger.exception('Error procesando salida NN genérica')
            elif q_nn:
                # Fallback: if CPU model available, run it on the frame; otherwise try to visualize raw NN tensor
                nn_packet = q_nn.tryGet()
                if nn_packet is not None:
                    if cpu_model is not None:
                        try:
                            # Ultralytics expects RGB
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            results = cpu_model(rgb, conf=cfg.get('model', {}).get('confidence_threshold', 0.4))
                            # Draw results
                            for r in results:
                                if r.boxes is None:
                                    continue
                                for box in r.boxes:
                                    cls_id = int(box.cls[0])
                                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                                    conf = float(box.conf[0])
                                    label = labels[cls_id] if labels and cls_id < len(labels) else str(cls_id)
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 200, 255), 2)
                                    cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                        except Exception:
                            logger.exception('Error ejecutando CPU fallback YOLO')
                    else:
                        try:
                            # visualize raw NN output as statistics
                            if hasattr(nn_packet, 'getFirstLayerFp16'):
                                vals = nn_packet.getFirstLayerFp16()
                                import numpy as _np
                                arr = _np.array(vals, dtype=_np.float32)
                            else:
                                arr = nn_packet.getData()
                            txt = f'NN out len={getattr(arr, "size", len(arr))} '
                            cv2.putText(frame, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                        except Exception:
                            logger.exception('Error procesando salida NN genérica')
            cur_fps = fps.tick()
            if cur_fps:
                cv2.putText(frame, f"FPS: {cur_fps:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if show_display:
                cv2.imshow('OAK Infer', frame)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
        cv2.destroyAllWindows()
        logger.info('Terminando inferencia y cerrando dispositivo.')


if __name__ == '__main__':
    main()
