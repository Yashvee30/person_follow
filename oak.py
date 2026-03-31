import cv2
import depthai as dai
import numpy as np

# Create pipeline
pipeline = dai.Pipeline()

# Create camera (new API)
cam = pipeline.create(dai.node.Camera)
cam.setBoardSocket(dai.CameraBoardSocket.RGB)
cam.setResolution(dai.CameraProperties.SensorResolution.THE_1080_P)
cam.setPreviewSize(300, 300)

# Create generic neural network node
nn = pipeline.create(dai.node.NeuralNetwork)
nn.setBlobPath(dai.BlobPath.fromZoo("face-detection-retail-0004"))

# Link camera → NN
cam.preview.link(nn.input)

# Output streams
xout_cam = pipeline.create(dai.node.XLinkOut)
xout_cam.setStreamName("cam")
cam.preview.link(xout_cam.input)

xout_nn = pipeline.create(dai.node.XLinkOut)
xout_nn.setStreamName("nn")
nn.out.link(xout_nn.input)

# Start device
with dai.Device(pipeline) as dev:
    q_cam = dev.getOutputQueue("cam", maxSize=4, blocking=False)
    q_nn = dev.getOutputQueue("nn", maxSize=4, blocking=False)

    while True:
        frame = q_cam.get().getCvFrame()
        nn_data = q_nn.get()

        detections = nn_data.getFirstLayerFp16()

        # Face model outputs 200 detections of 7 numbers each
        detections = np.array(detections).reshape(200, 7)

        h, w = frame.shape[:2]
        for det in detections:
            conf = det[2]
            if conf < 0.6:  # threshold
                continue

            x1 = int(det[3] * w)
            y1 = int(det[4] * h)
            x2 = int(det[5] * w)
            y2 = int(det[6] * h)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        cv2.imshow("OAK-D Lite Face Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()
