"""
Funciones utilitarias para exportar/converter modelos:
- exportar pesos YOLO -> ONNX usando Ultralytics
- convertir ONNX -> OpenVINO (Model Optimizer)
- opcional: usar blobconverter para generar .blob compatible con MyriadX

Estos helpers llaman a la CLI o a APIs si están disponibles.
"""
import subprocess
from pathlib import Path


def export_yolo_to_onnx(pt_model: str, out_onnx: str):
    cmd = [
        "python", "-m", "ultralytics", "export",
        "model=", pt_model,
        "format=onnx",
        "--simplify"
    ]
    # Prefer usar la API de ultralytics si está instalada; aquí usamos subprocess por compatibilidad
    subprocess.run(cmd, check=True)


def onnx_to_openvino(onnx_path: str, output_dir: str, input_shape: str = None):
    # Requiere OpenVINO Model Optimizer en PATH (mo)
    cmd = ["mo", "--input_model", onnx_path, "--output_dir", output_dir]
    if input_shape:
        cmd += ["--input_shape", input_shape]
    subprocess.run(cmd, check=True)


def openvino_to_blob(openvino_xml: str, openvino_bin: str, out_blob: str):
    # Opcional: usar blobconverter: pip install blobconverter
    try:
        from blobconverter import convert
        _ = convert(model=openvino_xml, format="openvino", version="2021.4", shaves=6)
    except Exception:
        # Fallback: documentar uso manual
        raise RuntimeError("Instalar blobconverter o compilar .blob manualmente según la documentación de DepthAI")
