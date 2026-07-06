import depthai as dai
from pathlib import Path

pipeline = dai.Pipeline()
cam = pipeline.createColorCamera()
cam.setPreviewSize(640, 480)
cam.setInterleaved(False)
cam.setFps(30)

manip = pipeline.createImageManip()
manip.initialConfig.setResize(640, 640)
manip.initialConfig.setKeepAspectRatio(False)
manip.setMaxOutputFrameSize(640 * 640 * 3)
cam.preview.link(manip.inputImage)

nn = pipeline.createNeuralNetwork()
blob_path = Path('models/yolov5n_openvino.blob').resolve()
print('blob exists', blob_path.exists(), blob_path)
nn.setBlobPath(str(blob_path))
manip.out.link(nn.input)

xout = pipeline.createXLinkOut()
xout.setStreamName('nn')
nn.out.link(xout.input)

with dai.Device(pipeline) as device:
    print('device created')
    q = device.getOutputQueue(name='nn', maxSize=4, blocking=False)
    for i in range(3):
        pkt = q.tryGet()
        print('pkt', pkt)
print('done')
