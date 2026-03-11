import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import butter, filtfilt
from typing import List, Tuple

class RPPGExtractor:
    def __init__(self, fps: float = 30.0):
        self.fps = fps
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Define MediaPipe indices for skin regions
        self.left_cheek_idx = [118, 119, 100, 120, 121, 114, 128, 47, 142, 203, 165]
        self.right_cheek_idx = [347, 348, 329, 349, 350, 343, 357, 277, 371, 423, 391]
        self.forehead_idx = [10, 109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152]

    def _get_roi_mean(self, frame: np.ndarray, landmarks, indices: List[int]) -> Tuple[float, float, float]:
        """Calculates the average R, G, B color for a given landmark region."""
        h, w, _ = frame.shape
        points = []
        for idx in indices:
            lm = landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            # Ensure coordinates are within image bounds
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            points.append([x, y])
            
        if not points:
            return 0.0, 0.0, 0.0
            
        # Draw a polygon bounding the ROI points to create a mask
        mask = np.zeros((h, w), dtype=np.uint8)
        hull = cv2.convexHull(np.array(points, dtype=np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        
        # Calculate mean color
        mean_r = cv2.mean(frame[:, :, 0], mask=mask)[0]
        mean_g = cv2.mean(frame[:, :, 1], mask=mask)[0]
        mean_b = cv2.mean(frame[:, :, 2], mask=mask)[0]
        
        return mean_r, mean_g, mean_b

    def extract_signals(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Extracts temporal RGB signals for the three skin regions.
        Input: list of RGB frames
        Output: signal matrix of shape (num_frames, 3 regions * 3 channels = 9)
        """
        signals = []
        
        # Last known valid signal to fall back on if face mesh fails
        last_valid = [0.0] * 9
        
        for frame in frames:
            results = self.face_mesh.process(frame)
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                
                # Extract RGB means for left cheek, right cheek, and forehead
                lc_r, lc_g, lc_b = self._get_roi_mean(frame, landmarks, self.left_cheek_idx)
                rc_r, rc_g, rc_b = self._get_roi_mean(frame, landmarks, self.right_cheek_idx)
                fh_r, fh_g, fh_b = self._get_roi_mean(frame, landmarks, self.forehead_idx)
                
                vals = [lc_r, lc_g, lc_b, rc_r, rc_g, rc_b, fh_r, fh_g, fh_b]
                signals.append(vals)
                last_valid = vals
            else:
                signals.append(last_valid)
                
        return np.array(signals)

    def filter_signals(self, signals: np.ndarray, lowcut: float = 0.7, highcut: float = 3.0) -> np.ndarray:
        """
        Applies a butterworth bandpass filter matching human heart rate frequencies.
        0.7 to 3.0 Hz corresponds to 42 to 180 beats per minute.
        """
        if len(signals) < 15: # Not enough temporal data to filter robustly
            return signals 
            
        nyq = 0.5 * self.fps
        low = lowcut / nyq
        high = highcut / nyq
        
        try:
            b, a = butter(5, [low, high], btype='band')
            # Fix filtfilt error when sequence length (30) is less than default padlen (33)
            pad_len = min(3 * max(len(a), len(b)), len(signals) - 1)
            filtered_signals = filtfilt(b, a, signals, axis=0, padlen=pad_len)
            return filtered_signals
        except Exception as e:
            # Fallback if filter design fails due to very short sequence
            return signals

    def process_video_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """End-to-end extraction and filtering representing the physiological temporal map."""
        if not frames:
            return np.zeros((64, 9)) # Default shape
            
        signals = self.extract_signals(frames)
        filtered = self.filter_signals(signals)
        return filtered
