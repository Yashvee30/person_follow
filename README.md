# Person Detection System (MobileNet + OpenCV)

A real-time person detection system built using MobileNet-SSD (Caffe model) and OpenCV.  
This project detects humans from live camera feed or video input and can be extended for robotics, surveillance, and tracking applications.

---

## Features

- Real-time person detection using webcam or video
- Lightweight MobileNet-SSD model for fast inference
- Pretrained Caffe model (no training required)
- Easy to integrate with robotics or embedded systems
- Modular Python implementation

---

## Model Information

- Model: MobileNet-SSD
- Framework: Caffe
- Input: Image / Video stream
- Output: Bounding boxes with class labels
- Supported classes: 20 object categories (including person)

Files used:
- deploy.prototxt → Model architecture file
- mobilenet_iter_73000.caffemodel → Pretrained weights

---

## Project Structure

person_detect/
deploy.prototxt
mobilenet_iter_73000.caffemodel
person.py
oak.py
README.md

---

## Requirements

Install dependencies using:

pip install opencv-python numpy

If using OAK / DepthAI:

pip install depthai

---

## How to Run

Clone the repository:

git clone https://github.com/Yashvee30/person_follow.git

cd person_detect

Run the detection script:

python person.py

---

## Working Flow

1. Capture frame from webcam or video
2. Load MobileNet-SSD model
3. Pass frame through neural network
4. Detect objects in the frame
5. Filter only "person" class
6. Draw bounding boxes and display output

---

## Applications

- Human detection systems
- Surveillance and monitoring
- Human-following robots
- Autonomous navigation systems
- Smart IoT devices

---

## Future Improvements

- Multi-person tracking system
- Integration with ROS2
- YOLO-based upgrade for better accuracy
- Depth estimation using stereo/OAK cameras
- Edge optimization for Jetson / Raspberry Pi

---

## Author

Yashvi Shah  
GitHub: https://github.com/Yashvee30

---

## License

This project is open-source and free to use under the MIT License.
