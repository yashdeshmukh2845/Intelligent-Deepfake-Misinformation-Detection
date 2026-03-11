import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Optional

class VideoProcessor:
    def __init__(self, target_frames: int = 64, img_size: int = 224):
        self.target_frames = target_frames
        self.img_size = img_size
        
        # Initialize MediaPipe Face Detection
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )

    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """Reads a video and uniformly samples `target_frames` frames."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
            
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count == 0:
            return []
            
        # Determine the frame indices to sample
        indices = np.linspace(0, frame_count - 1, self.target_frames, dtype=int)
        
        frames = []
        for idx in range(frame_count):
            ret, frame = cap.read()
            if not ret:
                break
            if idx in indices:
                # Convert BGR (OpenCV) to RGB (MediaPipe & PyTorch)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                
            if len(frames) == self.target_frames:
                break
                
        cap.release()
        
        # Pad with last frame if the video was too short
        while len(frames) > 0 and len(frames) < self.target_frames:
            frames.append(frames[-1])
            
        return frames

    def detect_and_crop_face(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detects the primary face in the frame and crops it."""
        results = self.face_detection.process(frame)
        
        if not results.detections:
            return None
            
        # Assume the first detection (usually highest confidence) is our primary face
        detection = results.detections[0]
        bboxC = detection.location_data.relative_bounding_box
        
        h, w, _ = frame.shape
        x_min = int(bboxC.xmin * w)
        y_min = int(bboxC.ymin * h)
        width = int(bboxC.width * w)
        height = int(bboxC.height * h)
        
        # Add a slight margin (e.g. 20%)
        margin_x = int(width * 0.2)
        margin_y = int(height * 0.2)
        
        x_start = max(0, x_min - margin_x)
        y_start = max(0, y_min - margin_y)
        x_end = min(w, x_min + width + margin_x)
        y_end = min(h, y_min + height + margin_y)
        
        face_crop = frame[y_start:y_end, x_start:x_end]
        
        if face_crop.size == 0:
            return None
            
        # Resize to standard input
        face_resized = cv2.resize(face_crop, (self.img_size, self.img_size))
        return face_resized

    def process_video(self, video_path: str) -> np.ndarray:
        """
        Process an entire video:
        1. Extract uniformly sampled frames.
        2. Detect and crop the face in each frame.
        3. Returns shape: (target_frames, img_size, img_size, 3)
        """
        frames = self.extract_frames(video_path)
        
        processed_faces = []
        for frame in frames:
            face = self.detect_and_crop_face(frame)
            if face is not None:
                processed_faces.append(face)
            else:
                # Fallback: if no face in this frame, use central crop or black
                if len(processed_faces) > 0:
                    processed_faces.append(processed_faces[-1])
                else:
                    # Very edge case: first frame has no face
                    processed_faces.append(cv2.resize(frame, (self.img_size, self.img_size)))
                    
        # Final safety check, ensure we have desired length 
        if not processed_faces:
            return np.zeros((self.target_frames, self.img_size, self.img_size, 3), dtype=np.uint8)
            
        while len(processed_faces) < self.target_frames:
            processed_faces.append(processed_faces[-1])
            
        return np.array(processed_faces[:self.target_frames])
