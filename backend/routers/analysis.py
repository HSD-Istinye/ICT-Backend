"""
Analysis Router - Handles video analysis endpoints
Enhanced with Advanced DeepFake Detection
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from datetime import datetime
import uuid
import os
import asyncio
import time

from models.schemas import AnalysisResponse, AnalysisResult, Explanation as ExplanationSchema, UserStats
from services.video_processor import VideoProcessor
from services.explainer import ExplainableAI
from services.analyzer import deepfake_analyzer
from database import get_db, async_session, AnalysisJob, Explanation as ExplanationModel, VideoFeature

router = APIRouter()

# In-memory storage for quick access (also saved to DB)
analysis_jobs = {}
video_processor = VideoProcessor()
explainer = ExplainableAI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...)
):
    """Upload a video and start deepfake analysis."""
    allowed_types = [
        "video/mp4", 
        "video/quicktime", 
        "video/x-msvideo",
        "video/x-matroska",
        "video/webm",
        "application/octet-stream",  # Some devices send this
    ]
    
    # Also check file extension as fallback
    allowed_extensions = ['.mp4', '.mov', '.avi', '.mkv', '.webm']
    file_ext = os.path.splitext(video.filename)[1].lower() if video.filename else ''
    
    if video.content_type not in allowed_types and file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Invalid file type: {video.content_type}, extension: {file_ext}")
    
    job_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{job_id}_{video.filename}")
    
    try:
        contents = await video.read()
        with open(file_path, "wb") as f:
            f.write(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {str(e)}")
    
    file_size = len(contents)
    
    # Save to database
    try:
        async with async_session() as session:
            db_job = AnalysisJob(
                id=uuid.UUID(job_id),
                status="processing",
                file_name=video.filename,
                file_size=file_size
            )
            session.add(db_job)
            await session.commit()
            print(f"[{job_id}] Job saved to database")
    except Exception as e:
        print(f"[{job_id}] Warning: Could not save to DB: {e}")
    
    analysis_jobs[job_id] = {
        "status": "processing",
        "file_path": file_path,
        "file_name": video.filename,
        "file_size": file_size,
        "created_at": datetime.now().isoformat()
    }
    
    background_tasks.add_task(process_video_analysis, job_id, file_path)
    
    return AnalysisResponse(job_id=job_id, status="processing")


async def process_video_analysis(job_id: str, file_path: str):
    """
    Background task to process video and detect deepfakes.
    Uses advanced CV algorithms: rPPG, Head Pose, MAR, EAR
    """
    import traceback
    start_time = time.time()
    
    try:
        print(f"[{job_id}] Starting analysis for: {file_path}")
        
        # Run advanced deepfake analysis
        result = await deepfake_analyzer.analyze_video(file_path)
        
        processing_time = int((time.time() - start_time) * 1000)
        print(f"[{job_id}] Analysis completed in {processing_time}ms")
        
        # Generate explanations based on detected issues
        explanations = generate_explanations_from_result(result)
        
        # Update in-memory storage
        analysis_jobs[job_id] = {
            "status": "completed",
            "verdict": "FAKE" if result.is_fake else "REAL",
            "confidence": result.confidence_score,  # Already 0-1 from analyzer
            "confidence_score": result.details.get("final_score", result.confidence_score * 100),  # 0-100 for display
            "explanations": [exp.model_dump() for exp in explanations],
            "details": result.details,
            "reason": result.reason,
            "processing_time_ms": processing_time,
            "analyzed_at": datetime.now().isoformat()
        }
        
        # Save results to database
        try:
            async with async_session() as session:
                # Update job
                job_uuid = uuid.UUID(job_id)
                stmt = select(AnalysisJob).where(AnalysisJob.id == job_uuid)
                db_result = await session.execute(stmt)
                db_job = db_result.scalar_one_or_none()
                
                if db_job:
                    db_job.status = "completed"
                    db_job.verdict = "FAKE" if result.is_fake else "REAL"
                    db_job.confidence = result.confidence_score  # Already 0-1 from analyzer
                    db_job.processing_time_ms = processing_time
                    db_job.completed_at = datetime.now()
                    
                    # Add explanations
                    for exp in explanations:
                        db_explanation = ExplanationModel(
                            job_id=job_uuid,
                            type=exp.type,
                            title=exp.title,
                            detail=exp.detail,
                            severity=exp.severity
                        )
                        session.add(db_explanation)
                    
                    # Add video features if available
                    details = result.details
                    if details:
                        db_features = VideoFeature(
                            job_id=job_uuid,
                            blink_rate=details.get("blink_count_per_30s"),
                            texture_anomaly=details.get("pulse_variance"),
                            temporal_consistency=details.get("head_max_velocity")
                        )
                        session.add(db_features)
                    
                    await session.commit()
                    print(f"[{job_id}] Results saved to database")
        except Exception as db_error:
            print(f"[{job_id}] Warning: Could not save results to DB: {db_error}")
        
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        print(f"[{job_id}] Analysis FAILED: {error_msg}")
        traceback.print_exc()
        analysis_jobs[job_id] = {"status": "failed", "error": error_msg}
        
        # Update database with error
        try:
            async with async_session() as session:
                job_uuid = uuid.UUID(job_id)
                stmt = select(AnalysisJob).where(AnalysisJob.id == job_uuid)
                db_result = await session.execute(stmt)
                db_job = db_result.scalar_one_or_none()
                if db_job:
                    db_job.status = "failed"
                    db_job.error_message = error_msg
                    await session.commit()
        except Exception:
            pass
            
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def generate_explanations_from_result(result) -> list:
    """Generate Explanation objects from analyzer result"""
    explanations = []
    details = result.details
    
    if not result.is_fake:
        # Video is REAL - add positive explanation
        reason_detail = "Tüm analiz kontrolleri başarılı"
        if not details.get("bio_reliable", True):
            reason_detail += " (Not: Uzak çekim - biyolojik analiz sınırlı)"
        
        return [ExplanationSchema(
            type="verified",
            title="✅ Video Doğrulandı",
            detail=reason_detail,
            severity="low"
        )]
    
    # Video is FAKE - generate explanations based on scores
    bio_score = details.get("bio_score", 0)
    geo_score = details.get("geo_score", 0)
    ai_score = details.get("ai_score", 0)
    
    # Bio score issues (blink, pulse)
    if bio_score >= 30:
        blink_count = details.get("blink_count", 0)
        blink_rate = details.get("blink_rate", 0)
        pulse_var = details.get("pulse_variance", 0)
        
        if blink_count == 0 and details.get("blink_veto_eligible", False):
            explanations.append(ExplanationSchema(
                type="blink_rate",
                title="👁️ Göz Kırpma Yok",
                detail=f"Video boyunca hiç göz kırpma tespit edilemedi",
                severity="high"
            ))
        elif blink_rate < 0.15 and details.get("bio_reliable", False):
            explanations.append(ExplanationSchema(
                type="blink_rate",
                title="👁️ Düşük Göz Kırpma",
                detail=f"Göz kırpma oranı çok düşük ({blink_rate:.2f}/s)",
                severity="medium"
            ))
        
        if pulse_var < 0.001 and details.get("bio_reliable", False):
            explanations.append(ExplanationSchema(
                type="pulse",
                title="💓 Nabız Sinyali Anomalisi",
                detail=f"Cilt rengi varyansı yapay düşük (varyans: {pulse_var:.5f})",
                severity="high"
            ))
    
    # Geo score issues (head, mouth)
    if geo_score >= 30:
        head_anomaly = details.get("head_anomaly_ratio", 0)
        mar_var = details.get("mar_variance", 0)
        
        if head_anomaly > 0.15:
            explanations.append(ExplanationSchema(
                type="head_pose",
                title="🗣️ Kafa Hareketi Anomalisi",
                detail=f"Kafa hareketlerinde tutarsızlık (%{head_anomaly*100:.0f})",
                severity="medium"
            ))
        
        if mar_var < 0.001:
            explanations.append(ExplanationSchema(
                type="lip_sync",
                title="👄 Ağız Hareketi Donuk",
                detail="Dudak hareketleri doğal değil, varyans çok düşük",
                severity="medium"
            ))
    
    # AI score issues
    if ai_score >= 30:
        ai_confidence = details.get("ai_confidence", 0)
        explanations.append(ExplanationSchema(
            type="ai_detection",
            title="🧠 AI Derin Analiz",
            detail=f"Yapay sinir ağı deepfake işareti tespit etti (güven: %{ai_confidence*100:.0f})",
            severity="high" if ai_confidence > 0.7 else "medium"
        ))
    
    # If VETO was triggered, add special explanation
    if details.get("veto_triggered", False):
        explanations.insert(0, ExplanationSchema(
            type="veto",
            title="🚨 Kritik Anomali",
            detail="Biyolojik analiz kesin sahte içerik tespit etti",
            severity="high"
        ))
    
    # Fallback if no specific explanations
    if not explanations:
        explanations.append(ExplanationSchema(
            type="general",
            title="⚠️ AI Tespiti",
            detail=result.reason if result.reason else "Birden fazla analizde sahte içerik işareti",
            severity="medium"
        ))
    
    return explanations


@router.get("/result/{job_id}")
async def get_result(job_id: str):
    """Get the analysis result for a specific job (enhanced)."""
    if job_id not in analysis_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = analysis_jobs[job_id]
    
    if job["status"] == "processing":
        raise HTTPException(status_code=202, detail="Analysis still in progress")
    
    if job["status"] == "failed":
        raise HTTPException(status_code=500, detail=job.get("error", "Analysis failed"))
    
    # Return enhanced response
    return {
        "job_id": job_id,
        "status": job["status"],
        "verdict": job["verdict"],
        "confidence": job["confidence"],
        "confidence_score": job.get("confidence_score", job["confidence"] * 100),
        "explanations": job["explanations"],
        "details": job.get("details", {}),
        "reason": job.get("reason", ""),
        "processing_time_ms": job.get("processing_time_ms", 0),
        "analyzed_at": job["analyzed_at"]
    }


@router.get("/stats", response_model=UserStats)
async def get_stats():
    """Get user statistics from database."""
    try:
        async with async_session() as session:
            # Total completed jobs
            total_stmt = select(func.count(AnalysisJob.id)).where(AnalysisJob.status == "completed")
            total_result = await session.execute(total_stmt)
            total = total_result.scalar() or 0
            
            # Fake detected count
            fake_stmt = select(func.count(AnalysisJob.id)).where(
                AnalysisJob.status == "completed",
                AnalysisJob.verdict == "FAKE"
            )
            fake_result = await session.execute(fake_stmt)
            fake_count = fake_result.scalar() or 0
            
            if total > 0:
                protection = ((total - fake_count) / total * 100)
            else:
                protection = 100.0
            
            return UserStats(
                videos_scanned=total,
                deepfakes_detected=fake_count,
                protection_score=round(protection, 1)
            )
    except Exception as e:
        print(f"Warning: Could not get stats from DB: {e}")
        # Fallback to in-memory
        completed = [j for j in analysis_jobs.values() if j.get("status") == "completed"]
        fakes = [j for j in completed if j.get("verdict") == "FAKE"]
        total = len(completed) if completed else 0
        fake_count = len(fakes) if fakes else 0
        protection = ((total - fake_count) / total * 100) if total > 0 else 100.0
        
        return UserStats(
            videos_scanned=total,
            deepfakes_detected=fake_count,
            protection_score=round(protection, 1)
        )


@router.get("/history")
async def get_history():
    """Get analysis history from database."""
    try:
        async with async_session() as session:
            stmt = select(AnalysisJob).where(
                AnalysisJob.status == "completed"
            ).order_by(AnalysisJob.created_at.desc()).limit(50)
            
            result = await session.execute(stmt)
            jobs = result.scalars().all()
            
            history = []
            for job in jobs:
                history.append({
                    "job_id": str(job.id),
                    "verdict": job.verdict,
                    "confidence": float(job.confidence) if job.confidence else 0,
                    "confidence_score": float(job.confidence) * 100 if job.confidence else 0,
                    "file_name": job.file_name,
                    "processing_time_ms": job.processing_time_ms,
                    "analyzed_at": job.completed_at.isoformat() if job.completed_at else job.created_at.isoformat()
                })
            
            return {"history": history}
    except Exception as e:
        print(f"Warning: Could not get history from DB: {e}")
        # Fallback to in-memory
        history = []
        for job_id, job in analysis_jobs.items():
            if job["status"] == "completed":
                history.append({
                    "job_id": job_id,
                    "verdict": job["verdict"],
                    "confidence": job["confidence"],
                    "confidence_score": job.get("confidence_score", job["confidence"] * 100),
                    "reason": job.get("reason", ""),
                    "analyzed_at": job["analyzed_at"]
                })
        return {"history": sorted(history, key=lambda x: x["analyzed_at"], reverse=True)}

