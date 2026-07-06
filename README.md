# TFMJuanAntonio

Repositorio de codigo del TFM de Juan Antonio Rodriguez Martinez.

El proyecto desarrolla un flujo experimental para clasificacion de incidentes
visuales a partir de imagenes recopiladas de forma automatizada, incluyendo:

- analisis y normalizacion de etiquetas;
- construccion de manifiestos reproducibles;
- revision manual y limpieza de datos;
- entrenamiento de clasificadores de imagen;
- bateria comparativa de arquitecturas de vision por computador;
- exportacion y pruebas de despliegue en camara Luxonis OAK-D.

## Contenido del repositorio

Este repositorio contiene solo codigo, configuraciones y documentacion ligera.
No se incluyen datasets, imagenes, checkpoints, blobs, modelos exportados ni
resultados intermedios pesados.

Estructura principal:

```text
configs/              Configuraciones base
dataset_analysis/     Scripts de analisis, limpieza y preparacion de datos
dataset_limpio/       Scripts para entrenar y analizar la bateria de modelos
detector_comparison/  Pruebas con detectores YOLO / open-vocabulary
edge/                 Scripts de inferencia y benchmark en Luxonis OAK
scripts/              Scripts de entrenamiento, exportacion y conversion
utils/                Utilidades compartidas
docs/                 Documentacion auxiliar
```

## Requisitos

Se recomienda Python 3.10.

```powershell
py -3.10 -m venv ent_virt310
.\ent_virt310\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Para PyTorch con CUDA puede ser preferible instalar primero la version indicada
por la pagina oficial de PyTorch para la GPU/driver disponible y despues el
resto de dependencias.

## Datos y modelos

Los scripts esperan que los datos, manifiestos o modelos existan localmente en
las rutas indicadas por cada comando. Estos artefactos no se versionan en GitHub
por tamano y reproducibilidad:

```text
datasets/
dataset_limpio/fire|flood|collapse|discard/
results/
outputs/
models/
*.pt, *.onnx, *.blob
```

## Ejemplos de uso

Analisis del dataset descargado:

```powershell
python dataset_analysis\analyze_downloaded_images.py --dataset-root ..\IncidentsDataset\data2\datos_extraidos
```

Entrenamiento de baseline:

```powershell
python scripts\train_classifier_baseline.py --epochs 1 --batch-size 8 --img-size 128 --device cuda
```

Bateria de modelos sobre `dataset_limpio`:

```powershell
cd dataset_limpio
python train_model_battery.py --epochs 10 --batch-size 128 --num-workers 8 --class-weights --amp
```

Benchmark de blobs en OAK:

```powershell
python edge\benchmark_oak_classifier_blobs.py --blob-glob "models\classifier_oak\incidents_resnet18_oak_*_sh*.blob"
```

## Nota

El repositorio es una copia limpia preparada para GitHub a partir de la carpeta
de trabajo `experimento1`. La carpeta original conserva los artefactos pesados
del experimento.
