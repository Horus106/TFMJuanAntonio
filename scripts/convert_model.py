"""
Script de utilidad para exportar modelos YOLO (Ultralytics) a ONNX, convertir ONNX -> OpenVINO y generar .blob para MyriadX.
Advertencia: requiere herramientas instaladas (ultralytics, openvino mo, blobconverter opcional).
"""
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging
from utils.logger import get_logger

logger = get_logger('convert_model')


def run_cmd(cmd):
    logger.info('Ejecutando: ' + ' '.join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f'Comando falló: {e}')
        raise


def export_yolo_to_onnx(pt_model: str, out_onnx: str):
    # Usa ultralytics desde la API para exportar el modelo a ONNX
    from ultralytics import YOLO

    pt_model = str(pt_model)
    path_obj = Path(pt_model)
    if not path_obj.exists() and not pt_model.endswith('.pt'):
        pt_model = pt_model + '.pt'

    out = Path(out_onnx)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(pt_model)
    exported_path = model.export(format='onnx', simplify=True, project=str(out.parent), name=out.stem)
    if exported_path:
        return str(Path(exported_path).resolve())

    # Fallback: buscar .onnx en carpeta
    candidate = out.parent / 'best.onnx'
    if candidate.exists():
        return str(candidate)
    for f in out.parent.glob('*.onnx'):
        return str(f)
    raise FileNotFoundError('ONNX no generado en salida esperada')


def onnx_to_openvino(onnx_path: str, output_dir: str, input_shape: str = None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = ['mo', '--input_model', onnx_path, '--output_dir', str(out)]
    if input_shape:
        cmd += ['--input_shape', input_shape]
    run_cmd(cmd)
    # MO genera .xml y .bin
    xmls = list(out.glob('*.xml'))
    if not xmls:
        raise FileNotFoundError('No se generó .xml de OpenVINO')
    return str(xmls[0])


def _write_blob_result(result, out_blob: str):
    p = Path(out_blob)
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(result, (bytes, bytearray)):
        with open(p, 'wb') as f:
            f.write(result)
        return str(p)
    result_path = Path(result)
    if result_path.is_file():
        if result_path.resolve() != p.resolve():
            import shutil
            shutil.copyfile(result_path, p)
        return str(p)
    raise ValueError(f'blobconverter returned unsupported result: {result}')


def openvino_to_blob(xml_path: str, out_blob: str, shaves: int = 6):
    # Intentar usar blobconverter
    try:
        from blobconverter import from_openvino
        logger.info('Usando blobconverter.from_openvino')
        result = from_openvino(xml_path, shaves=shaves)
        return _write_blob_result(result, out_blob)
    except Exception as e:
        logger.error('blobconverter no disponible o fallo: ' + str(e))
        logger.info('Alternativa: usar herramientas DepthAI/BlobConverter en entorno con soporte.')
        raise


def onnx_to_blob(onnx_path: str, out_blob: str, shaves: int = 6):
    try:
        from blobconverter import from_onnx
        logger.info('Usando blobconverter.from_onnx')
        result = from_onnx(onnx_path, shaves=shaves)
        return _write_blob_result(result, out_blob)
    except Exception as e:
        logger.error('blobconverter.from_onnx no disponible o fallo: ' + str(e))
        raise


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pt', type=str, help='Ruta a .pt (Ultralytics), por ejemplo yolov5n.pt o yolov5n')
    parser.add_argument('--onnx_out', type=str, default='models/yolov5n.onnx')
    parser.add_argument('--ov_out', type=str, default='models/openvino')
    parser.add_argument('--blob_out', type=str, default='models/yolov5n_openvino.blob')
    args = parser.parse_args()

    if not args.pt:
        logger.info('No se proporcionó --pt; usando modelo Ultralytics pretrained yolov5n.pt')
        args.pt = 'yolov5n.pt'

    onnx = export_yolo_to_onnx(args.pt, args.onnx_out)

    try:
        xml = onnx_to_openvino(onnx, args.ov_out)
        blob = openvino_to_blob(xml, args.blob_out)
    except Exception as e:
        logger.warning('No se pudo generar blob vía OpenVINO; intentando conversión directa desde ONNX. ' + str(e))
        blob = onnx_to_blob(onnx, args.blob_out)

    logger.info(f'Generado blob en: {blob}')
