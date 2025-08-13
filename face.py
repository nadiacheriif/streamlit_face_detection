import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from datetime import datetime

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_faces(scale_factor, min_neighbors, rect_color_bgr):
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    stframe = st.empty()
    st.write("Press 'Q' on the webcam window to stop...")

    snapshot_saved = False
    while True:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access the webcam.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), rect_color_bgr, 2)

        # Display the frame in an OpenCV window
        cv2.imshow('Face Detection - Press Q to Quit', frame)

        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            # Save snapshot on exit
            if not snapshot_saved:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"detected_faces_{timestamp}.png"
                cv2.imwrite(filename, frame)
                st.success(f"📸 Snapshot saved as: {filename}")
                snapshot_saved = True
            break

    cap.release()
    cv2.destroyAllWindows()

def app():
    st.title("👤 Face Detection using Viola-Jones Algorithm")
    st.markdown("""
    This application uses your **webcam** and the **Viola-Jones algorithm** to detect faces in real-time.
    
    Instructions:
    - Allow access to your webcam.
    - Choose the rectangle color and tune detection parameters.
    - Click "Start Face Detection" to begin.
    - Press **'Q'** in the webcam window to stop and save a snapshot.
    """)

    # Color Picker
    rect_color = st.color_picker("Pick a color for the detection rectangle", "#00FF00")
    rect_color_bgr = tuple(int(rect_color.lstrip('#')[i:i+2], 16) for i in (4, 2, 0))  # Convert to BGR

    # Detection parameters
    scale_factor = st.slider("Scale Factor (1.05 - 2.0)", 1.05, 2.0, 1.3, 0.05)
    min_neighbors = st.slider("Min Neighbors (1 - 10)", 1, 10, 5)

    if st.button("▶️ Start Face Detection"):
        detect_faces(scale_factor, min_neighbors, rect_color_bgr)

if __name__ == "__main__":
    app()
