"""
Convierte un modelo ONNX a blob compatible con OAK/MyriadX usando BlobConverter.

Requiere acceso a la API de BlobConverter salvo que se use una instancia local.
El modelo ONNX generado por export_classifier_for_oak.py ya incluye la
normalizacion ImageNet dentro del grafo, por lo que aqui se compila esperando
entrada U8 desde la camara y conversion interna a FP16 en MyriadX.
"""
import argparse
import shutil
from pathlib import Path

import blobconverter


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def main():
    parser = argparse.ArgumentParser(description="Convierte ONNX a blob OAK con BlobConverter.")
    parser.add_argument("--onnx", required=True, help="Ruta al modelo .onnx")
    parser.add_argument("--output-dir", default="models/classifier_oak", help="Directorio de salida")
    parser.add_argument("--shaves", type=int, default=6, help="SHAVEs para MyriadX")
    parser.add_argument("--data-type", default="FP16", help="Precision de conversion")
    parser.add_argument("--version", default="2022.1", help="Version OpenVINO usada por BlobConverter")
    parser.add_argument(
        "--compile-params",
        default="-ip U8",
        help="Parametros extra del compilador. -ip U8 permite entrada de camara U8.",
    )
    parser.add_argument("--no-cache", action="store_true", help="Fuerza nueva conversion")
    args = parser.parse_args()

    onnx_path = resolve_path(args.onnx)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    blob_path = blobconverter.from_onnx(
        model=str(onnx_path),
        data_type=args.data_type,
        optimizer_params=[],
        shaves=args.shaves,
        version=args.version,
        compile_params=[args.compile_params] if args.compile_params else None,
        use_cache=not args.no_cache,
    )

    destination = output_dir / f"{onnx_path.stem}_sh{args.shaves}.blob"
    shutil.copy2(blob_path, destination)

    print(f"Blob generado: {destination}", flush=True)
    print(f"BlobConverter cache/origen: {blob_path}", flush=True)


if __name__ == "__main__":
    main()
