# Face Mask Detection

## Description

This project implements a face mask detection system using deep learning. It uses a MobileNetV2-based convolutional neural network to classify whether a person in an image or video is wearing a face mask or not. The model is trained on a dataset of images with and without masks and can perform real-time detection using a webcam.

## Features

- Binary classification: Detects presence or absence of face masks
- Real-time video detection using OpenCV
- Transfer learning with MobileNetV2 pre-trained on ImageNet
- Data visualization and preprocessing

## Requirements

- Python 3.7+
- TensorFlow 2.x
- Keras
- OpenCV (cv2)
- NumPy
- Pandas
- Matplotlib
- Pillow (PIL)

## Installation

1. Clone this repository:
   ```
   git clone <repository-url>
   cd face-mask-detection
   ```

2. Install the required packages:
   ```
   pip install tensorflow opencv-python numpy pandas matplotlib pillow
   ```

3. Download the Haar cascade classifier for face detection (if not present):
   - The code uses `haarcascade_frontalface_default.xml` from OpenCV. Ensure OpenCV is installed properly.

## Dataset

The dataset should be organized as follows:
```
data/
├── with_mask/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── without_mask/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

Place your training images in the respective folders. The model expects RGB images that will be resized to 224x224 pixels.

## Usage

### Training the Model

1. Open the `Face_Mask_Detection.ipynb` notebook in Jupyter.
2. Run the cells sequentially to:
   - Load and preprocess the data
   - Build and train the MobileNetV2 model
   - Evaluate the model performance

### Real-time Detection

1. Ensure the trained model `mask_detection_mobilenetv2.h5` is in the project directory.
2. Run the notebook cells for real-time detection.
3. The application will use your webcam to detect faces and classify mask usage.

## Model Architecture

- Base: MobileNetV2 (pre-trained on ImageNet, frozen layers)
- Additional layers:
  - Global Average Pooling
  - Dense (128 units, ReLU)
  - Dropout (0.5)
  - Dense (2 units, Softmax for binary classification)

## Training Details

- Input size: 224x224x3
- Optimizer: Adam (learning rate: 1e-4)
- Loss: Categorical Crossentropy
- Metrics: Accuracy
- Data augmentation: Included via ImageDataGenerator

## Results

The model achieves high accuracy on the test set. For specific metrics, refer to the notebook outputs.
