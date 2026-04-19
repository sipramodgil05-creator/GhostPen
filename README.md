# GhostPen: Air Drawing Recognition System

GhostPen is a real-time computer vision system that enables users to write or draw in the air using their fingertip. It uses a standard webcam to track hand motion, render strokes on screen, and classify gestures using deep learning.

---

## Overview

GhostPen bridges the gap between natural human gestures and digital input. By eliminating the need for physical contact, it provides a hygienic, accessible, and low-cost interaction method.

---

## Features

- Real-time air drawing using fingertip tracking  
- Hand landmark detection with high precision  
- Gesture recognition using LSTM neural networks  
- Instant visual feedback and predictions  
- No specialized hardware required  

---

## Tech Stack

- Python  
- OpenCV  
- MediaPipe  
- TensorFlow / Keras  

---

## System Architecture

```
Webcam Input → Hand Tracking → Trajectory Mapping → LSTM Classification → UI Output
```

### Modules

- **Webcam Module**  
  Captures live video frames using OpenCV  

- **Tracking Module**  
  Uses MediaPipe to detect 21 hand landmarks and extract fingertip coordinates  

- **Drawing Module**  
  Maps fingertip movement into a visible drawing trail  

- **Buffer Module**  
  Maintains a rolling sequence of recent points for temporal modeling  

- **Recognition Module**  
  Processes input sequences and predicts gestures with confidence scores  

---

## Model Details

- Input: Sequence of (x, y) fingertip coordinates  
- Architecture:
  - 2 LSTM layers  
  - Dropout layers  
  - Dense output layer with Softmax  
- Loss Function: Categorical Crossentropy  
- Optimizer: Adam  

---

## Dataset

- Custom air-drawn gesture dataset  
- Classes:
  - Alphabets (A, B, C)  
  - Shapes (Circle, Square, Triangle)  
- 50–100 samples per class  

### Augmentation Techniques

- Rotation  
- Speed variation  
- Horizontal flipping  

---

## Performance

- Real-time predictions with low latency  
- Validation accuracy above 80 percent  

### Limitations

- Performance affected by poor lighting and cluttered backgrounds  
- Similar gestures may be misclassified  
- Fast or shaky movements reduce accuracy  

---

## Installation

```bash
git clone https://github.com/your-username/ghostpen.git
cd ghostpen
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py
```

- Position your hand in front of the webcam  
- Use your index finger to draw in the air  
- The system will display and classify your gesture in real time  

---

## Future Work

- Expand recognition to full alphabet and digits  
- Improve model accuracy with advanced architectures (BiLSTM, Transformers)  
- Deploy on mobile and edge devices (TensorFlow Lite)  
- Integrate with AR/VR interfaces  
- Support multimodal interaction  

---

## Contributing

Contributions are welcome. Please open an issue to discuss major changes before submitting a pull request.

---

## License

This project is licensed under the MIT License.

---

## Acknowledgment

This project builds upon advancements in computer vision and deep learning frameworks, particularly MediaPipe, OpenCV, and TensorFlow.

---
