"""
Pydantic Models / Schemas for API
"""

from pydantic import BaseModel
from typing import List
from datetime import datetime


class AnalysisResponse(BaseModel):
    """Response when starting video analysis"""
    job_id: str
    status: str


class Explanation(BaseModel):
    """Explainable AI - Why is it fake?"""
    type: str
    title: str
    detail: str
    severity: str  # "high", "medium", "low"


class AnalysisResult(BaseModel):
    """Complete analysis result"""
    job_id: str
    status: str
    verdict: str  # "FAKE" or "REAL"
    confidence: float
    explanations: List[Explanation]
    analyzed_at: datetime


class UserStats(BaseModel):
    """User statistics"""
    videos_scanned: int
    deepfakes_detected: int
    protection_score: float


class VideoFeatures(BaseModel):
    """Extracted video features for analysis"""
    blink_rate: float
    lip_sync_delay: float
    texture_anomaly: float
    face_boundary_blur: float
    temporal_consistency: float
