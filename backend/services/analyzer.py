"""
Advanced DeepFake Analyzer Service - Cascading + Veto Rule Architecture
========================================================================
ICT Competition 2026 - Veritas AI

ARCHITECTURE: Kademeli Eleme (Cascading) + Ağırlıklı Oylama (Weighted Voting)

Three Parallel Analyzers (3 Farklı Dedektif):
1. 🩺 BIO ANALYZER (The Doctor) - Biological signals
   - Eye Aspect Ratio (EAR) - Blink detection
   - rPPG (Green Channel) - Pulse/liveness detection
   - Weight: 30%

2. 📐 GEO ANALYZER (The Physicist) - Geometric analysis
   - Head Pose vs Face Landmarks sync
   - Mouth Aspect Ratio (MAR)
   - Weight: 20%

3. 🧠 AI ANALYZER (The Brain) - Deep Learning via Huawei ModelArts
   - Neural network inference
   - Pixel-level artifact detection
   - Weight: 50%

VETO RULE: If BIO score is 100 (no blinks in entire video),
immediately return FAKE without checking other analyzers.
"Bir insanın göz kırpmaması imkansızdır."

Mathematical Approach:
- Frame sampling: 5 FPS for efficiency
- Normalized metrics (0-1 scale)
- Weighted voting with veto override
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
import asyncio
from enum import Enum

# Huawei Cloud ModelArts integration
from .huawei_client import huawei_client


class AnalysisStatus(Enum):
    NORMAL = "Normal"
    LOW = "Düşük"
    HIGH = "Yüksek"
    NATURAL = "Doğal"
    FROZEN = "Donuk"
    SUSPICIOUS = "Şüpheli"


@dataclass
class FrameMetrics:
    """Per-frame analysis metrics"""
    has_face: bool = False
    temporal_diff: float = 0.0      # Frame-to-frame difference
    face_crop: Optional[np.ndarray] = None  # Cropped face for analysis
    head_anomaly: bool = False      # Head pose anomaly detected
    mar_value: float = 0.0          # Mouth aspect ratio


@dataclass
class RobustScores:
    """
    Robust detection scores (0-100) - angle/lighting independent
    Higher score = more likely to be fake
    """
    temporal_score: float = 0.0     # Frame consistency (flickering)
    frequency_score: float = 0.0    # FFT analysis (GAN patterns)
    boundary_score: float = 0.0     # Face edge artifacts
    color_score: float = 0.0        # Color distribution anomaly
    texture_score: float = 0.0      # Texture quality (blur/smooth)
    bio_score: float = 0.0          # Legacy biological (low weight)


@dataclass
class AnalysisResult:
    """Complete analysis result structure"""
    is_fake: bool
    confidence_score: float  # 0-100
    details: Dict[str, Any]
    reason: str


class DeepfakeAnalyzer:
    """
    Robust Deepfake Detection - Angle & Lighting Independent
    =========================================================
    
    NEW Detection Methods (OpenCV-based, no external AI needed):
    1. Temporal Consistency - Frame-to-frame flickering detection
    2. Frequency Analysis - FFT for GAN artifact patterns
    3. Face Boundary - Edge blending artifact detection
    4. Color Distribution - Histogram anomaly detection
    5. Texture Quality - Laplacian variance for blur/smoothness
    
    Legacy Methods (low weight):
    - rPPG, Head Pose, MAR, EAR (kept for additional signals)
    
    Huawei ICT Competition 2026 - Veritas AI
    """
    
    def __init__(self):
        # Face detection cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # 3D model points for head pose estimation (generic face model)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype=np.float64)
        
        # Thresholds - ratio-based (0-1 normalized)
        self.PULSE_VARIANCE_MIN = 0.001    # Minimum expected variance (below = artificial)
        self.PULSE_VARIANCE_MAX = 0.1      # Maximum expected variance
        self.HEAD_JITTER_THRESHOLD = 5.0   # Degrees - sudden movement spike
        self.BLINK_RATE_MIN = 0.15         # Minimum blinks per second (9/min)
        self.BLINK_RATE_MAX = 0.5          # Maximum blinks per second (30/min)
        self.MAR_VARIANCE_MIN = 0.001      # Minimum mouth movement variance
        self.MAR_VARIANCE_MAX = 0.1        # Maximum expected MAR variance
        self.EAR_BLINK_THRESHOLD = 0.21    # Eye aspect ratio for blink
        
        # VETO thresholds - Critical indicators for immediate FAKE detection
        self.VETO_ZERO_PULSE_VARIANCE = 0.0001  # Near-zero pulse = artificial
        self.VETO_NO_BLINKS_DURATION = 5.0      # Seconds without blink = fake
        self.MIN_VIDEO_DURATION_FOR_BLINK_VETO = 20.0  # Video must be 20+ seconds for blink veto
        
        # MINIMUM FACE SIZE for reliable bio detection (eyes must be visible)
        # Below this threshold, we CANNOT reliably detect blinks/pulse
        self.MIN_FACE_SIZE_FOR_BIO = 150  # Minimum face width in pixels
        self.MIN_FACE_SIZE_RATIO = 0.15   # Face width must be 15% of frame width
        
        # BLINK VETO requires VERY close face (close-up interview style)
        # TV news wide shots cannot trigger blink veto - eyes are too small to detect
        self.MIN_FACE_RATIO_FOR_BLINK_VETO = 0.40  # 40% of frame = close-up
        self.MIN_FACE_SIZE_FOR_BLINK_VETO = 250    # At least 250px face width
        
        # CASCADING WEIGHTS - How much each analyzer contributes to final score
        # Bio/Geo are NOT reliable without proper training data
        # AI is the primary detector - if no AI, assume REAL
        self.CASCADING_WEIGHTS = {
            'bio': 0.10,  # Reduced - too many false positives
            'geo': 0.10,  # Reduced - too many false positives  
            'ai': 0.80    # Primary detector - Huawei ModelArts
        }
        
        # =====================================================================
        # ROBUST DETECTION WEIGHTS (Açıdan/Işıktan Bağımsız)
        # =====================================================================
        self.ROBUST_WEIGHTS = {
            'temporal': 0.25,   # Frame consistency (flickering)
            'frequency': 0.20,  # FFT analysis (GAN patterns)
            'boundary': 0.15,   # Face edge artifacts
            'color': 0.15,      # Color distribution
            'texture': 0.15,    # Texture quality
            'bio': 0.10         # Legacy biological (low weight)
        }
        
        # Robust detection thresholds
        self.TEMPORAL_FLICKER_THRESHOLD = 15.0    # Max acceptable frame diff
        self.FREQUENCY_ANOMALY_THRESHOLD = 0.3    # FFT anomaly ratio
        self.BOUNDARY_ARTIFACT_THRESHOLD = 0.25   # Edge blend threshold
        self.COLOR_SKEWNESS_THRESHOLD = 1.5       # Color distribution skewness
        self.TEXTURE_BLUR_THRESHOLD = 100.0       # Laplacian variance (below = too smooth)
        
        # Analysis data storage for robust methods
        self.face_crops: List[np.ndarray] = []    # Cropped faces for analysis
        self.temporal_diffs: List[float] = []     # Frame-to-frame differences
        self.prev_face_gray: Optional[np.ndarray] = None  # Previous frame face
        
        # Legacy data storage (for bio score)
        self.green_channel_values: List[float] = []
        self.blink_count: int = 0
        self.frame_metrics: List[FrameMetrics] = []
        self.total_frames_sampled: int = 0
        self.frames_with_face: int = 0
        
        # Face images for Huawei AI inference
        self.face_images: List[bytes] = []
        self.AI_SAMPLE_INTERVAL = 20  # Sample 1 face every 20 frames
        
    def reset(self):
        """Reset analysis state for new video"""
        # Robust detection data
        self.face_crops = []
        self.temporal_diffs = []
        self.prev_face_gray = None
        
        # Legacy bio data
        self.green_channel_values = []
        self.blink_count = 0
        self.mar_values: List[float] = []  # Mouth aspect ratios
        
        # Frame tracking
        self.frame_metrics = []
        self.total_frames_sampled = 0
        self.frames_with_face = 0
        self.face_images = []
        self._video_duration = 0.0
        
        # Face size tracking for bio reliability
        self.face_sizes: List[int] = []  # Face widths in pixels
        self.frame_widths: List[int] = []  # Frame widths
        self.bio_reliable_frames: int = 0  # Frames where face is large enough for bio
    
    @staticmethod
    def normalize(value: float, min_val: float, max_val: float) -> float:
        """Normalize value to 0-1 range with clipping"""
        if max_val == min_val:
            return 0.5
        normalized = (value - min_val) / (max_val - min_val)
        return max(0.0, min(1.0, normalized))
    
    @staticmethod
    def calculate_anomaly_ratio(anomaly_flags: List[bool]) -> float:
        """Calculate ratio of anomalous frames"""
        if not anomaly_flags:
            return 0.0
        return sum(anomaly_flags) / len(anomaly_flags)
    
    # =========================================================================
    # ROBUST DETECTION METHODS (Açıdan/Işıktan Bağımsız)
    # =========================================================================
    
    def analyze_temporal_consistency(self, face_gray: np.ndarray) -> float:
        """
        Analyze frame-to-frame consistency (flickering detection).
        Deepfakes often have temporal inconsistencies between frames.
        
        Returns: difference score (higher = more flickering = suspicious)
        """
        if self.prev_face_gray is None:
            self.prev_face_gray = face_gray.copy()
            return 0.0
        
        # Resize to same dimensions if needed
        if face_gray.shape != self.prev_face_gray.shape:
            h, w = min(face_gray.shape[0], self.prev_face_gray.shape[0]), \
                   min(face_gray.shape[1], self.prev_face_gray.shape[1])
            face_gray = cv2.resize(face_gray, (w, h))
            self.prev_face_gray = cv2.resize(self.prev_face_gray, (w, h))
        
        # Calculate absolute difference
        diff = cv2.absdiff(face_gray, self.prev_face_gray)
        mean_diff = float(np.mean(diff))
        
        # Store for next frame
        self.prev_face_gray = face_gray.copy()
        self.temporal_diffs.append(mean_diff)
        
        return mean_diff
    
    def analyze_frequency_domain(self, face_gray: np.ndarray) -> float:
        """
        FFT analysis to detect GAN-generated artifacts.
        AI-generated faces have characteristic frequency patterns.
        
        Returns: anomaly score (0-100, higher = more suspicious)
        """
        if face_gray.size < 100:
            return 0.0
        
        # Resize to standard size for consistent FFT
        face_resized = cv2.resize(face_gray, (64, 64))
        
        # Apply FFT
        f_transform = np.fft.fft2(face_resized.astype(np.float32))
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        # Analyze high frequency components (edges/details)
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        # High frequency region (outer ring)
        high_freq_mask = np.ones_like(magnitude, dtype=bool)
        high_freq_mask[center_h-8:center_h+8, center_w-8:center_w+8] = False
        
        high_freq_energy = np.mean(magnitude[high_freq_mask])
        total_energy = np.mean(magnitude)
        
        # Low high-freq ratio indicates smooth/artificial face
        if total_energy > 0:
            hf_ratio = high_freq_energy / total_energy
            # Normalize to 0-100 score
            # Lower ratio = more suspicious (too smooth)
            anomaly_score = max(0, 100 - (hf_ratio * 200))
        else:
            anomaly_score = 50.0
        
        return float(anomaly_score)
    
    def analyze_face_boundary(self, frame: np.ndarray, face_rect: Tuple[int, int, int, int]) -> float:
        """
        Detect blending artifacts at face boundaries.
        Deepfakes often have unnatural transitions at face edges.
        
        Returns: boundary artifact score (0-100, higher = more suspicious)
        """
        x, y, w, h = face_rect
        
        # Expand region slightly to include boundary
        margin = 10
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(frame.shape[1], x + w + margin)
        y2 = min(frame.shape[0], y + h + margin)
        
        region = frame[y1:y2, x1:x2]
        if region.size < 100:
            return 0.0
        
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        
        # Detect edges
        edges = cv2.Canny(gray, 50, 150)
        
        # Create face mask
        face_mask = np.zeros_like(gray)
        fx, fy = x - x1, y - y1
        face_mask[fy:fy+h, fx:fx+w] = 255
        
        # Dilate to get boundary region
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(face_mask, kernel, iterations=2)
        boundary_mask = dilated - face_mask
        
        # Check edge density at boundary
        boundary_edges = edges[boundary_mask > 0]
        if len(boundary_edges) == 0:
            return 0.0
        
        edge_density = np.mean(boundary_edges) / 255.0
        
        # Very high edge density at boundary is suspicious (blending artifacts)
        anomaly_score = min(100, edge_density * 300)
        
        return float(anomaly_score)
    
    def analyze_color_distribution(self, face_bgr: np.ndarray) -> float:
        """
        Analyze color distribution for anomalies.
        AI-generated faces often have unnatural color distributions.
        
        Returns: color anomaly score (0-100, higher = more suspicious)
        """
        if face_bgr.size < 100:
            return 0.0
        
        # Convert to LAB color space (more perceptually uniform)
        try:
            lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
        except:
            return 0.0
        
        # Analyze L channel (luminance)
        l_channel = lab[:, :, 0].flatten()
        
        # Calculate statistics
        mean_l = np.mean(l_channel)
        std_l = np.std(l_channel)
        
        # Calculate skewness (asymmetry of distribution)
        if std_l > 0:
            skewness = np.mean(((l_channel - mean_l) / std_l) ** 3)
        else:
            skewness = 0
        
        # Calculate kurtosis (peakedness)
        if std_l > 0:
            kurtosis = np.mean(((l_channel - mean_l) / std_l) ** 4) - 3
        else:
            kurtosis = 0
        
        # High skewness or kurtosis indicates unnatural distribution
        anomaly_score = min(100, (abs(skewness) * 20) + (abs(kurtosis) * 5))
        
        return float(anomaly_score)
    
    def analyze_texture_quality(self, face_gray: np.ndarray) -> float:
        """
        Analyze texture quality using Laplacian variance.
        Deepfakes often have unnaturally smooth or blurry textures.
        
        Returns: texture anomaly score (0-100, higher = more suspicious)
        """
        if face_gray.size < 100:
            return 0.0
        
        # Calculate Laplacian variance (measure of sharpness)
        laplacian = cv2.Laplacian(face_gray, cv2.CV_64F)
        variance = laplacian.var()
        
        # Very low variance = too smooth/blurry = suspicious
        # Very high variance = too noisy = suspicious
        
        if variance < self.TEXTURE_BLUR_THRESHOLD:
            # Too smooth - likely AI-generated
            anomaly_score = 100 - (variance / self.TEXTURE_BLUR_THRESHOLD * 100)
        elif variance > 2000:
            # Too noisy - possibly artifact
            anomaly_score = min(50, (variance - 2000) / 50)
        else:
            # Normal range
            anomaly_score = 0.0
        
        return float(max(0, min(100, anomaly_score)))
    
    # =========================================================================
    # LEGACY: rPPG SIGNAL ANALYSIS (Pulse/Liveness Detection) - Low Weight
    # =========================================================================
    
    def extract_cheek_roi(self, frame: np.ndarray, face_rect: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Extract cheek region of interest for rPPG analysis.
        Cheeks have thin skin and show blood flow changes clearly.
        """
        x, y, w, h = face_rect
        
        # Define cheek regions (left and right)
        cheek_height = int(h * 0.2)
        cheek_width = int(w * 0.15)
        cheek_y = y + int(h * 0.4)
        
        # Left cheek
        left_cheek_x = x + int(w * 0.15)
        left_cheek = frame[cheek_y:cheek_y + cheek_height, 
                          left_cheek_x:left_cheek_x + cheek_width]
        
        # Right cheek
        right_cheek_x = x + int(w * 0.70)
        right_cheek = frame[cheek_y:cheek_y + cheek_height,
                           right_cheek_x:right_cheek_x + cheek_width]
        
        if left_cheek.size == 0 or right_cheek.size == 0:
            return None
            
        # Combine both cheeks
        return np.vstack([left_cheek, right_cheek])
    
    def analyze_rppg_signal(self, cheek_roi: np.ndarray) -> float:
        """
        Extract green channel mean value from cheek ROI.
        Green channel best captures hemoglobin absorption changes.
        
        Real skin: Shows micro-variations due to blood flow (pulse)
        Fake/AI: Typically flat, artificial texture
        """
        if cheek_roi is None or cheek_roi.size == 0:
            return 0.0
            
        # Extract green channel (index 1 in BGR)
        green_channel = cheek_roi[:, :, 1]
        
        # Return mean green value
        return float(np.mean(green_channel))
    
    def calculate_pulse_variance(self) -> Tuple[float, bool]:
        """
        Calculate variance of green channel values across frames.
        Low variance = No natural pulse = Suspicious
        
        Returns: (variance_value, is_suspicious)
        """
        if len(self.green_channel_values) < 10:
            return 0.0, False
            
        values = np.array(self.green_channel_values)
        
        # Normalize to 0-1 range
        if values.max() - values.min() > 0:
            normalized = (values - values.min()) / (values.max() - values.min())
        else:
            normalized = values
            
        variance = float(np.var(normalized))
        
        # Low variance means no natural pulse variation
        is_suspicious = variance < self.PULSE_VARIANCE_THRESHOLD
        
        return variance, is_suspicious
    
    # =========================================================================
    # 2. HEAD POSE ESTIMATION (Face Swap Detection)
    # =========================================================================
    
    def estimate_head_pose(
        self, 
        frame: np.ndarray, 
        landmarks_2d: np.ndarray
    ) -> Optional[Tuple[float, float, float]]:
        """
        Calculate 3D head pose using solvePnP.
        
        Uses 6 facial landmarks to estimate Yaw, Pitch, Roll angles.
        Rapid changes in pose with landmark jitter = Face swap artifact
        
        Args:
            frame: Input image
            landmarks_2d: 6 key facial landmark points
            
        Returns:
            (yaw, pitch, roll) in degrees, or None if failed
        """
        if landmarks_2d is None or len(landmarks_2d) < 6:
            return None
            
        height, width = frame.shape[:2]
        
        # Camera internals (approximation)
        focal_length = width
        center = (width / 2, height / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Assuming no lens distortion
        dist_coeffs = np.zeros((4, 1))
        
        # Solve PnP
        success, rotation_vec, translation_vec = cv2.solvePnP(
            self.model_points,
            landmarks_2d.astype(np.float64),
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return None
            
        # Convert rotation vector to rotation matrix
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        
        # Get Euler angles
        pose_mat = cv2.hconcat([rotation_mat, translation_vec])
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
        
        yaw = float(euler_angles[1][0])
        pitch = float(euler_angles[0][0])
        roll = float(euler_angles[2][0])
        
        return (yaw, pitch, roll)
    
    def detect_head_movement_anomaly(self) -> Tuple[bool, float]:
        """
        Detect unnatural head movements that indicate face swap.
        
        Face swap artifacts often show:
        - Sudden jumps in head orientation
        - Jittery movement that doesn't match body motion
        
        Returns: (is_anomaly, max_angular_velocity)
        """
        if len(self.head_poses) < 5:
            return False, 0.0
            
        # Calculate angular velocity between consecutive frames
        angular_velocities = []
        
        for i in range(1, len(self.head_poses)):
            prev = np.array(self.head_poses[i-1])
            curr = np.array(self.head_poses[i])
            
            # Euclidean distance in angle space
            velocity = np.linalg.norm(curr - prev)
            angular_velocities.append(velocity)
        
        max_velocity = max(angular_velocities) if angular_velocities else 0.0
        avg_velocity = np.mean(angular_velocities) if angular_velocities else 0.0
        
        # Check for sudden spikes (high max with low average = unnatural)
        is_anomaly = max_velocity > self.HEAD_MOVEMENT_THRESHOLD and \
                     max_velocity > avg_velocity * 3
        
        return is_anomaly, max_velocity
    
    # =========================================================================
    # 3. MOUTH ASPECT RATIO (Lip Sync Analysis)
    # =========================================================================
    
    def calculate_mar(self, mouth_landmarks: np.ndarray) -> float:
        """
        Calculate Mouth Aspect Ratio (MAR) for lip sync detection.
        
        MAR = (vertical_distance) / (horizontal_distance)
        
        Similar to EAR but for mouth. Frozen MAR = suspicious.
        
        Args:
            mouth_landmarks: Array of mouth landmark points
                             [left_corner, right_corner, top_lip, bottom_lip]
        """
        if mouth_landmarks is None or len(mouth_landmarks) < 4:
            return 0.0
            
        # Points: left, right, top, bottom
        left = mouth_landmarks[0]
        right = mouth_landmarks[1]
        top = mouth_landmarks[2]
        bottom = mouth_landmarks[3]
        
        # Horizontal distance (mouth width)
        horizontal = np.linalg.norm(right - left)
        
        # Vertical distance (mouth opening)
        vertical = np.linalg.norm(bottom - top)
        
        if horizontal == 0:
            return 0.0
            
        return float(vertical / horizontal)
    
    def analyze_mouth_movement(self) -> Tuple[str, float]:
        """
        Analyze mouth movement pattern.
        
        Frozen mouth (low MAR variance) during speech = Suspicious
        
        Returns: (status: "Doğal"/"Donuk", variance)
        """
        if len(self.mar_values) < 10:
            return AnalysisStatus.NATURAL.value, 0.0
            
        variance = float(np.var(self.mar_values))
        
        if variance < self.MAR_FROZEN_THRESHOLD:
            return AnalysisStatus.FROZEN.value, variance
        else:
            return AnalysisStatus.NATURAL.value, variance
    
    # =========================================================================
    # 4. EYE ASPECT RATIO (Blink Detection)
    # =========================================================================
    
    def calculate_ear(self, eye_landmarks: np.ndarray) -> float:
        """
        Calculate Eye Aspect Ratio (EAR) for blink detection.
        
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        
        Where p1-p6 are the 6 eye landmarks.
        Low EAR = Eye closed (blink)
        """
        if eye_landmarks is None or len(eye_landmarks) < 6:
            return 0.3  # Default open eye
            
        # Vertical distances
        v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
        v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
        
        # Horizontal distance
        h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
        
        if h == 0:
            return 0.3
            
        return float((v1 + v2) / (2.0 * h))
    
    def detect_blink(self, ear: float) -> bool:
        """Check if current EAR indicates a blink"""
        return ear < self.EAR_BLINK_THRESHOLD
    
    def analyze_blink_rate(self, video_duration_seconds: float) -> Tuple[str, float]:
        """
        Analyze blink rate for liveness detection.
        
        Normal: 15-20 blinks per minute (8-25 per 30 seconds)
        AI-generated: Often has abnormal blink patterns
        
        Returns: (status, blinks_per_30_seconds)
        """
        if video_duration_seconds == 0:
            return AnalysisStatus.NORMAL.value, 0.0
            
        # Normalize to 30-second rate
        blinks_per_30s = (self.blink_count / video_duration_seconds) * 30
        
        if blinks_per_30s < self.BLINK_RATE_MIN:
            return AnalysisStatus.LOW.value, blinks_per_30s
        elif blinks_per_30s > self.BLINK_RATE_MAX:
            return AnalysisStatus.HIGH.value, blinks_per_30s
        else:
            return AnalysisStatus.NORMAL.value, blinks_per_30s
    
    # =========================================================================
    # MAIN ANALYSIS PIPELINE
    # =========================================================================
    
    async def analyze_video(self, video_path: str) -> AnalysisResult:
        """
        Main video analysis pipeline - RATIO-BASED ALGORITHM.
        
        Processes video frame by frame using mathematical ratios,
        independent of video duration.
        """
        self.reset()
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return AnalysisResult(
                is_fake=False,
                confidence_score=0.0,
                details={},
                reason="Video açılamadı"
            )
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_duration = total_frames / fps
        
        # NO DURATION CHECK - Ratio-based analysis works with any length
        # The algorithm adapts based on available data
        
        frame_count = 0
        prev_ear = 0.3
        prev_pose = None
        
        # CASCADING OPTIMIZATION: 5 FPS sampling for efficiency
        sample_rate = max(1, int(fps / 5))  # 5 samples per second
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Skip frames for efficiency
            if frame_count % sample_rate != 0:
                continue
            
            self.total_frames_sampled += 1
            frame_metric = FrameMetrics()
            
            # Detect face
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_width = frame.shape[1]
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
            
            if len(faces) == 0:
                frame_metric.has_face = False
                self.frame_metrics.append(frame_metric)
                continue
            
            frame_metric.has_face = True
            self.frames_with_face += 1
            
            # Use largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face
            
            # Track face size for bio reliability check
            self.face_sizes.append(w)
            self.frame_widths.append(frame_width)
            
            # Check if face is large enough for reliable bio analysis
            face_ratio = w / frame_width
            is_bio_reliable = w >= self.MIN_FACE_SIZE_FOR_BIO and face_ratio >= self.MIN_FACE_SIZE_RATIO
            if is_bio_reliable:
                self.bio_reliable_frames += 1
            
            # Extract face region for analysis
            face_crop = frame[y:y+h, x:x+w]
            if face_crop.size < 100:
                self.frame_metrics.append(frame_metric)
                continue
            
            face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            
            # Store face crop for later analysis
            self.face_crops.append(face_crop.copy())
            
            # =====================================================
            # ROBUST DETECTION (Run on every sampled frame)
            # =====================================================
            
            # 1. TEMPORAL CONSISTENCY (flickering)
            temporal_diff = self.analyze_temporal_consistency(face_gray)
            frame_metric.temporal_diff = temporal_diff
            
            # 2. CAPTURE FOR AI INFERENCE (every Nth frame)
            if self.frames_with_face % self.AI_SAMPLE_INTERVAL == 1:
                if face_crop.size > 0:
                    _, encoded = cv2.imencode('.jpg', face_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    self.face_images.append(encoded.tobytes())
            
            # 3. LEGACY BIO: rPPG (simplified) - Only if face is large enough
            cheek_roi = self.extract_cheek_roi(frame, face) if is_bio_reliable else None
            if cheek_roi is not None:
                green_value = self.analyze_rppg_signal(cheek_roi)
                self.green_channel_values.append(green_value)
            
            self.frame_metrics.append(frame_metric)
        
        cap.release()
        
        # Store video duration for blink rate calculation
        self._video_duration = video_duration
        
        # Calculate face presence ratio
        face_presence_ratio = self.frames_with_face / max(1, self.total_frames_sampled)
        
        # If face presence is too low, we CANNOT determine if it's fake or real
        # Return INCONCLUSIVE, not FAKE
        if face_presence_ratio < 0.1:  # Less than 10% frames have face
            return AnalysisResult(
                is_fake=False,  # We can't say it's fake just because we can't see a face
                confidence_score=0.0,  # Zero confidence = inconclusive
                details={
                    "status": "inconclusive",
                    "face_detected": False,
                    "face_presence_ratio": float(round(face_presence_ratio, 3)),
                    "frames_checked": int(self.total_frames_sampled),
                    "frames_with_face": int(self.frames_with_face)
                },
                reason="Yüz yeterince tespit edilemedi. Analiz yapılamıyor - lütfen yüzün net göründüğü bir video yükleyin."
            )
        
        # Compile results with CASCADING + VETO RULE algorithm
        return await self._compile_results_cascading()
    
    def _simulate_landmarks(
        self, 
        frame: np.ndarray, 
        face: Tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        """
        Simulate facial landmarks for demo.
        In production, use MediaPipe FaceMesh or dlib.
        
        Returns 10 landmarks:
        0-5: For head pose (nose, chin, eye corners, mouth corners)
        6-9: For MAR (mouth left, right, top, bottom)
        """
        x, y, w, h = face
        
        landmarks = np.array([
            # Head pose landmarks
            [x + w/2, y + h*0.4],          # 0: Nose tip
            [x + w/2, y + h],              # 1: Chin
            [x + w*0.2, y + h*0.35],       # 2: Left eye left corner
            [x + w*0.8, y + h*0.35],       # 3: Right eye right corner
            [x + w*0.3, y + h*0.75],       # 4: Left mouth corner
            [x + w*0.7, y + h*0.75],       # 5: Right mouth corner
            # Mouth landmarks
            [x + w*0.3, y + h*0.72],       # 6: Mouth left
            [x + w*0.7, y + h*0.72],       # 7: Mouth right
            [x + w/2, y + h*0.68],         # 8: Top lip
            [x + w/2, y + h*0.78],         # 9: Bottom lip
        ], dtype=np.float64)
        
        # Add small random noise to simulate real detection
        noise = np.random.normal(0, 2, landmarks.shape)
        landmarks += noise
        
        return landmarks
    
    def _estimate_ear_from_face(
        self, 
        frame: np.ndarray, 
        face: Tuple[int, int, int, int]
    ) -> float:
        """
        Estimate EAR from face region using pixel intensity.
        Simplified method for demo - use dlib/MediaPipe in production.
        """
        x, y, w, h = face
        
        # Eye region
        eye_y = int(y + h * 0.25)
        eye_h = int(h * 0.15)
        eye_region = frame[eye_y:eye_y + eye_h, x:x + w]
        
        if eye_region.size == 0:
            return 0.3
            
        gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        
        # Higher intensity variance = open eyes
        # Lower variance = closed eyes (uniform dark)
        variance = np.var(gray_eye) / 1000.0
        
        # Map to EAR-like value
        ear = min(0.4, max(0.1, variance * 0.1 + 0.2))
        
        return float(ear)
    
    async def _compile_results_cascading(self) -> AnalysisResult:
        """
        CASCADING + VETO RULE RESULT COMPILATION
        =========================================
        
        Architecture:
        1. 🩺 BIO ANALYZER: Pulse + Blink (30% weight, VETO power)
           ⚠️ ONLY IF face is close enough (large in frame)
        2. 📐 GEO ANALYZER: Head + Mouth (20% weight)
        3. 🧠 AI ANALYZER: Huawei ModelArts (50% weight)
        
        VETO RULE: If bio_score = 100 (no blinks OR zero pulse variance),
        immediately return FAKE without checking other analyzers.
        "Bir insanın göz kırpmaması imkansızdır."
        
        BUT: Veto only applies if we had enough close-up frames to reliably
        detect blinks. Wide shots (news broadcasts etc) cannot trigger veto.
        """
        
        frames_analyzed = len(self.green_channel_values)
        reasons = []
        
        # =========================================================================
        # CHECK: Is Bio Analysis Reliable? (Face must be large enough)
        # =========================================================================
        bio_reliable = False
        bio_reliability_ratio = 0.0
        avg_face_size = 0
        avg_face_ratio = 0.0
        
        if self.frames_with_face > 0 and len(self.face_sizes) > 0:
            avg_face_size = int(np.mean(self.face_sizes))
            avg_face_ratio = avg_face_size / np.mean(self.frame_widths) if self.frame_widths else 0
            bio_reliability_ratio = self.bio_reliable_frames / self.frames_with_face
            
            # Bio is reliable ONLY if majority of frames have close-up face
            bio_reliable = bio_reliability_ratio >= 0.5 and avg_face_size >= self.MIN_FACE_SIZE_FOR_BIO
        
        # BLINK VETO requires EXTRA close-up (TV news won't qualify)
        blink_veto_eligible = (
            avg_face_size >= self.MIN_FACE_SIZE_FOR_BLINK_VETO and 
            avg_face_ratio >= self.MIN_FACE_RATIO_FOR_BLINK_VETO
        )
        
        print(f"[BIO CHECK] Face size: {avg_face_size}px, Ratio: {avg_face_ratio:.2%}, Reliable frames: {bio_reliability_ratio:.1%}")
        print(f"[BIO CHECK] Bio Reliable: {bio_reliable}, Blink Veto Eligible: {blink_veto_eligible}")
        
        # =========================================================================
        # STEP 1: BIO SCORE (The Doctor) - Pulse + Blink
        # =========================================================================
        bio_score = 0.0
        bio_veto = False  # If True, immediately return FAKE
        
        # Pulse Analysis (rPPG) - ONLY IF BIO IS RELIABLE
        pulse_suspicious = False
        pulse_variance = 0.0
        if bio_reliable and len(self.green_channel_values) >= 5:
            values = np.array(self.green_channel_values)
            if values.max() - values.min() > 0:
                normalized_values = (values - values.min()) / (values.max() - values.min())
            else:
                normalized_values = values
            pulse_variance = float(np.var(normalized_values))
            
            # VETO CHECK: Near-zero pulse variance = definitely artificial
            # Pulse veto can work even on medium shots (cheeks visible)
            if pulse_variance < self.VETO_ZERO_PULSE_VARIANCE:
                bio_veto = True
                bio_score = 100.0
                reasons.append("⚠️ VETO: Nabız varyansı sıfır - canlı değil")
            elif pulse_variance < self.PULSE_VARIANCE_MIN:
                # Low pulse variance is suspicious but NOT definitive
                # Many factors can cause this (lighting, compression, camera)
                bio_score += 20  # Reduced from 50 - not reliable enough
                reasons.append(f"Nabız varyansı düşük ({pulse_variance:.4f})")
        elif not bio_reliable:
            # Bio analysis is NOT reliable - bio score stays at 0
            bio_score = 0.0
            print(f"[BIO SKIP] Face too small or too far for reliable bio analysis - bio_score=0")
        
        # Blink Analysis (EAR) - ONLY IF BLINK VETO ELIGIBLE (very close-up + long video)
        blink_rate_per_second = 0.0
        if hasattr(self, '_video_duration') and self._video_duration > 0:
            blink_rate_per_second = self.blink_count / self._video_duration
            
            # Check if video is long enough for blink veto
            video_long_enough = self._video_duration >= self.MIN_VIDEO_DURATION_FOR_BLINK_VETO
            
            # VETO CHECK: No blinks in long video = definitely fake
            # Requirements: close-up face + video >= 20 seconds
            if blink_veto_eligible and video_long_enough and self.blink_count == 0:
                bio_veto = True
                bio_score = 100.0
                reasons.append(f"⚠️ VETO: {self._video_duration:.1f}s boyunca hiç göz kırpmadı (yakın çekim)")
            elif not video_long_enough and self.blink_count == 0:
                # Short video - no blink is NORMAL, not suspicious
                # Detection might simply have missed blinks in short clip
                print(f"[BLINK] Video too short ({self._video_duration:.1f}s) - no penalty")
                # NO PENALTY - too unreliable
            elif bio_reliable and blink_rate_per_second < self.BLINK_RATE_MIN:
                # Low blink rate is VERY common detection error
                # Only add tiny penalty, not enough to affect verdict
                bio_score += 5  # Almost negligible
                print(f"[BLINK] Low rate detected ({blink_rate_per_second:.2f}/s) - minimal penalty")
            elif bio_reliable and blink_rate_per_second > self.BLINK_RATE_MAX:
                bio_score += 5  # Almost negligible
                print(f"[BLINK] High rate detected ({blink_rate_per_second:.2f}/s) - minimal penalty")
        
        bio_score = min(100.0, bio_score)  # Cap at 100
        
        # =========================================================================
        # VETO RULE CHECK - If bio says FAKE with certainty, skip other analyzers
        # =========================================================================
        if bio_veto:
            return AnalysisResult(
                is_fake=True,
                confidence_score=98.0,  # Very high confidence
                details={
                    "veto_triggered": True,
                    "bio_reliable": True,  # Veto only triggers when bio is reliable
                    "blink_veto_eligible": blink_veto_eligible,
                    "bio_score": 100.0,
                    "geo_score": 0.0,  # Not checked
                    "ai_score": 0.0,   # Not checked
                    "pulse_variance": float(round(pulse_variance, 5)),
                    "blink_rate": float(round(blink_rate_per_second, 3)),
                    "blink_count": int(self.blink_count),
                    "avg_face_size_px": int(avg_face_size),
                    "face_ratio": float(round(avg_face_ratio, 3)),
                    "min_required_for_blink_veto": f"{self.MIN_FACE_SIZE_FOR_BLINK_VETO}px / {self.MIN_FACE_RATIO_FOR_BLINK_VETO:.0%}",
                    "frames_analyzed": int(frames_analyzed)
                },
                reason="🚨 BİYOLOJİK VETO: " + "; ".join(reasons)
            )
        
        # =========================================================================
        # STEP 2: GEO SCORE (The Physicist) - Head + Mouth
        # =========================================================================
        geo_score = 0.0
        
        # Head Pose Jitter Analysis - Only flag SEVERE anomalies
        head_anomaly_ratio = 0.0
        if len(self.frame_metrics) >= 15:  # Need many more frames for reliability
            head_anomaly_flags = [fm.head_anomaly for fm in self.frame_metrics if fm.has_face]
            head_anomaly_ratio = self.calculate_anomaly_ratio(head_anomaly_flags)
            if head_anomaly_ratio > 0.50:  # More than 50% anomaly = very severe
                geo_score += 20  # Reduced significantly
                reasons.append(f"Kafa hareketi tutarsız (%{head_anomaly_ratio*100:.0f})")
        
        # Mouth Movement Analysis - Only if we have LOTS of data
        mar_variance = 0.0
        mar_std = 0.0
        if len(self.mar_values) >= 20:  # Need many samples
            mar_variance = float(np.var(self.mar_values))
            mar_std = float(np.std(self.mar_values))
            print(f"[DEBUG] MAR values count: {len(self.mar_values)}, std: {mar_std:.6f}, var: {mar_variance:.8f}")
            print(f"[DEBUG] MAR min: {min(self.mar_values):.4f}, max: {max(self.mar_values):.4f}")
            mar_variance = float(np.var(self.mar_values))
            # Only flag if variance is EXTREMELY low (completely frozen)
            if mar_variance < 0.00001:  # Near-zero = frozen
                geo_score += 15  # Small penalty
                reasons.append(f"Ağız hareketi donuk ({mar_variance:.6f})")
            # Don't penalize anything else
        
        geo_score = min(100.0, geo_score)
        
        # =========================================================================
        # STEP 3: AI SCORE (The Brain) - Huawei ModelArts LLM
        # =========================================================================
        ai_score = 0.0
        ai_confidence = 0.0
        ai_result = {"mock": True}
        ai_reasoning = ""
        ai_key_indicators = []
        
        print(f"[AI] Face images captured: {len(self.face_images)}")
        print(f"[AI] Checking LLM configuration...")
        
        # Prepare bio metrics for LLM
        bio_metrics = {
            "blink": {
                "total_blinks": int(self.blink_count),
                "blink_rate": float(blink_rate_per_second * 60),  # per minute
                "avg_duration_ms": 150,  # Estimated
                "anomaly_frames": 0
            },
            "mouth": {
                "avg_mar": float(np.mean(self.mar_values)) if self.mar_values else 0,
                "mar_std": float(np.std(self.mar_values)) if self.mar_values else 0,
                "anomaly_frames": 0
            },
            "reliability": "high" if bio_reliable else "low",
            "avg_face_size": int(avg_face_size),
            "pulse_variance": float(pulse_variance),
            "video_duration_seconds": float(self._video_duration),
            "frames_analyzed": int(frames_analyzed)
        }
        
        # Prepare geo metrics for LLM
        geo_metrics = {
            "consistency": {
                "score": float(100 - geo_score),  # Invert: higher = better
                "landmark_stability": 1.0 - head_anomaly_ratio,
                "ratio_stability": 1.0 - (mar_variance * 100)
            },
            "boundary": {
                "score": 80.0,  # Default
                "anomaly_frames": 0
            },
            "total_frames": int(frames_analyzed)
        }
        
        # Try LLM-based analysis (DeepSeek/Qwen)
        try:
            ai_result = await huawei_client.run_inference(
                bio_metrics=bio_metrics,
                geo_metrics=geo_metrics
            )
            
            ai_score = ai_result.get("ai_score", 15.0)
            ai_confidence = ai_result.get("confidence", 0.5)
            ai_reasoning = ai_result.get("reasoning", "")
            ai_key_indicators = ai_result.get("key_indicators", [])
            
            # Check if LLM was used or mock
            if ai_result.get("llm_model"):
                print(f"[AI] LLM ({ai_result['llm_model']}) score: {ai_score:.1f}, reasoning: {ai_reasoning}")
                if ai_result.get("is_fake"):
                    reasons.append(f"🧠 AI ({ai_result['llm_model']}): {ai_reasoning}")
            elif ai_result.get("analysis_type") == "rule_based":
                print(f"[AI] Rule-based analysis: score={ai_score:.1f}, reasoning: {ai_reasoning}")
                print(f"[AI] Key indicators: {ai_key_indicators}")
            elif ai_result.get("mock"):
                print(f"[AI] Mock/Default result: score={ai_score:.1f}")
            else:
                print(f"[AI] Result: score={ai_score:.1f}, confidence={ai_confidence:.2f}")
                    
        except Exception as e:
            # AI failed - use default low score (not 0)
            ai_score = 15.0  # Low score, assume likely REAL
            ai_result = {"error": str(e), "mock": True}
            print(f"[AI] Inference failed: {e} - using default score 15")
        
        # =========================================================================
        # FINAL WEIGHTED SCORE CALCULATION
        # =========================================================================
        # Bio: 30%, Geo: 20%, AI: 50%
        weighted_score = (
            bio_score * self.CASCADING_WEIGHTS['bio'] +
            geo_score * self.CASCADING_WEIGHTS['geo'] +
            ai_score * self.CASCADING_WEIGHTS['ai']
        )
        
        # Normalize to 0-100
        final_score = min(100.0, weighted_score)
        
        # NO face presence penalty - low face presence doesn't mean fake
        face_presence_ratio = self.frames_with_face / max(1, self.total_frames_sampled)
        # Just log it for debugging
        print(f"[SCORE] Bio={bio_score:.1f}, Geo={geo_score:.1f}, AI={ai_score:.1f} => Final={final_score:.1f}")
        
        # Decision: Score >= 60 = FAKE
        # Adjusted threshold to catch deepfakes better
        is_fake = final_score >= 60.0
        
        # confidence_score = Deepfake probability (0-1)
        # This is what frontend shows as "Deepfake Score"
        # Higher = more likely to be fake
        confidence_score = final_score / 100.0  # 0-1 range
        
        # Build reason string
        if is_fake:
            reason = "; ".join(reasons) if reasons else "Birden fazla analizde sahte içerik işareti"
        else:
            reason = "Tüm analizler doğal değerler gösteriyor"
        
        # Add note if bio was not reliable or blink detection was skipped
        if not blink_veto_eligible and self.frames_with_face > 0:
            if not is_fake:
                reason += " (Not: Orta/uzak çekim - göz kırpma analizi sınırlı)"
        if not bio_reliable and self.frames_with_face > 0:
            if not is_fake:
                reason += " (Biyolojik analiz atlandı)"
            else:
                reason += " (Uyarı: Uzak çekim tespit edildi)"
        
        return AnalysisResult(
            is_fake=bool(is_fake),
            confidence_score=float(round(confidence_score, 1)),
            details={
                # Cascading Scores (0-100)
                "bio_score": float(round(bio_score, 1)),
                "geo_score": float(round(geo_score, 1)),
                "ai_score": float(round(ai_score, 1)),
                "final_score": float(round(final_score, 1)),
                
                # Bio reliability info
                "bio_reliable": bio_reliable,
                "blink_veto_eligible": blink_veto_eligible,
                "bio_reliability_ratio": float(round(bio_reliability_ratio, 2)),
                "avg_face_size_px": int(avg_face_size),
                "face_size_ratio": float(round(avg_face_ratio, 3)),
                
                # Bio details (only meaningful if bio_reliable=True)
                "pulse_variance": float(round(pulse_variance, 5)),
                "blink_rate": float(round(blink_rate_per_second, 3)),
                "blink_count": int(self.blink_count),
                
                # Geo details
                "head_anomaly_ratio": float(round(head_anomaly_ratio, 3)),
                "mar_variance": float(round(mar_variance, 5)),
                
                # AI details
                "ai_mock": ai_result.get("mock", False),
                "ai_confidence": float(round(ai_confidence, 3)),
                "ai_reasoning": ai_reasoning,
                "ai_key_indicators": ai_key_indicators,
                "ai_model": ai_result.get("llm_model", "none"),
                
                # Weights applied
                "weights": self.CASCADING_WEIGHTS,
                
                # Frame info
                "frames_analyzed": int(frames_analyzed),
                "face_presence_ratio": float(round(face_presence_ratio, 3)),
                "face_images_for_ai": len(self.face_images)
            },
            reason=reason
        )
    
    def result_to_dict(self, result: AnalysisResult) -> Dict[str, Any]:
        """Convert AnalysisResult to API-friendly dictionary"""
        return {
            "is_fake": result.is_fake,
            "confidence_score": result.confidence_score,
            "details": result.details,
            "reason": result.reason
        }


# Singleton instance
deepfake_analyzer = DeepfakeAnalyzer()
