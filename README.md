# Face Mask Detection System

A real-time Face Mask Detection system that classifies whether a person 
is wearing a mask or not using Deep Learning and Computer Vision.

## Tech Stack
- Python
- OpenCV
- TensorFlow / Keras
- CNN (Convolutional Neural Network)
- Haarcascade Classifier
- NumPy

## Features
- Real-time face detection using webcam
- Classifies face as **Mask** or **No Mask**
- Displays warning message when mask is not detected
- Image preprocessing for better accuracy

## How it Works
1. OpenCV captures live video from webcam
2. Haarcascade detects faces in each frame
3. Detected face is preprocessed and resized
4. CNN model predicts — Mask or No Mask
5. Result is displayed on screen in real-time

## How to Run
1. Clone the repository
2. Install dependencies:
   pip install -r requirements.txt
3. Run the application:
   python mask_detection.py

## Requirements
- Python 3.x
- TensorFlow
- OpenCV
- NumPy
