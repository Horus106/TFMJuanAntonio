"""
Exporta el clasificador final a ONNX para su conversion posterior a blob OAK.

El checkpoint entrenado espera tensores normalizados con media/desviacion de
ImageNet. Para simplificar el despliegue en OAK, se exporta un wrapper que
acepta entradas tipo imagen en rango [0, 255] con layout NCHW y normaliza dentro
del grafo antes de ejecutar ResNet18.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision import models


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_CHECKPOINT = (
    "results/"
    "classification_manual_batches01_02_720_hflip_resnet18_pretrained_lr1e4_ls01_cw_epochs8/"
    "best.pt"
)


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def build_resnet18(num_classes, dropout=0.0):
    model = models.resnet18(weights=None)
    if dropout > 0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(model.fc.in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class OakInputWrapper(nn.Module):
    """Convierte imagen [0,255] NCHW a normalizacion ImageNet y ejecuta modelo."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        x = x / 255.0
        x = (x - self.mean) / self.std
        return self.model(x)


def main():
    parser = argparse.ArgumentParser(description="Exporta clasificador ResNet18 a ONNX para OAK.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Checkpoint .pt entrenado.")
    parser.add_argument("--output-dir", default="models/classifier_oak", help="Directorio de salida.")
    parser.add_argument("--img-size", type=int, default=224, help="Resolucion fija de entrada exportada.")
    parser.add_argument("--opset", type=int, default=11, help="ONNX opset.")
    parser.add_argument("--output-name", default="", help="Nombre del .onnx; por defecto incluye img-size.")
    args = parser.parse_args()

    checkpoint_path = resolve_path(args.checkpoint)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    classes = checkpoint.get("classes") or ["fire", "flood", "collapse", "discard"]
    config = checkpoint.get("config", {})
    model_name = checkpoint.get("model_name", config.get("model", "resnet18"))
    dropout = float(config.get("dropout", 0.0) or 0.0)

    if model_name != "resnet18":
        raise ValueError(f"Exportacion OAK implementada para resnet18, recibido: {model_name}")

    model = build_resnet18(num_classes=len(classes), dropout=dropout)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    export_model = OakInputWrapper(model).eval()
    dummy = torch.zeros(1, 3, args.img_size, args.img_size, dtype=torch.float32)

    output_name = args.output_name or f"incidents_resnet18_oak_{args.img_size}.onnx"
    onnx_path = output_dir / output_name

    torch.onnx.export(
        export_model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )

    metadata = {
        "checkpoint": str(checkpoint_path),
        "onnx": str(onnx_path),
        "model_name": model_name,
        "classes": classes,
        "num_classes": len(classes),
        "img_size": args.img_size,
        "opset": args.opset,
        "input_layout": "NCHW",
        "input_range": "[0,255]",
        "normalization": "ImageNet mean/std inside ONNX graph",
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_acc": checkpoint.get("val_acc"),
    }

    (output_dir / f"{onnx_path.stem}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / f"{onnx_path.stem}_classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    print(f"ONNX exportado: {onnx_path}", flush=True)
    print(f"Clases: {', '.join(classes)}", flush=True)
    print(f"Entrada esperada: NCHW 1x3x{args.img_size}x{args.img_size}, rango [0,255]", flush=True)


if __name__ == "__main__":
    main()
