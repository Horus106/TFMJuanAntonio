import blobconverter
print('blobconverter version:', getattr(blobconverter, '__version__', 'unknown'))
print('has from_openvino:', hasattr(blobconverter, 'from_openvino'))
print('has from_onnx:', hasattr(blobconverter, 'from_onnx'))
print('has from_zoo:', hasattr(blobconverter, 'from_zoo'))
print('has from_pytorch:', hasattr(blobconverter, 'from_pytorch'))
