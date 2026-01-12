import cv2
import numpy as np

# Load YOLOv3 (OpenCV compatible)
net = cv2.dnn.readNet(
    "models/yolov3.weights",
    "models/yolov3.cfg"
)

with open("models/coco.names", "r") as f:
    classes = f.read().splitlines()

img = cv2.imread("image.jpg")
height, width, _ = img.shape

blob = cv2.dnn.blobFromImage(
    img, 1/255, (416, 416), (0, 0, 0), swapRB=True, crop=False
)

net.setInput(blob)
outputs = net.forward(net.getUnconnectedOutLayersNames())

for output in outputs:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > 0.5:
            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w = int(detection[2] * width)
            h = int(detection[3] * height)

            x = int(center_x - w / 2)
            y = int(center_y - h / 2)

            label = classes[class_id]

            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"{label} {confidence:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

cv2.imshow("YOLOv3 Object Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
