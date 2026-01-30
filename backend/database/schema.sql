-- =============================================
-- Veritas AI - PostgreSQL Database Schema
-- Huawei ICT Competition 2026
-- =============================================

-- Create database (run this separately in pgAdmin)
-- CREATE DATABASE veritas_ai;

-- Connect to veritas_ai database before running the rest

-- =============================================
-- USERS TABLE
-- =============================================
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email VARCHAR(255) UNIQUE NOT NULL,
    username VARCHAR(100) UNIQUE NOT NULL,
    hashed_password VARCHAR(255) NOT NULL,
    is_active BOOLEAN DEFAULT TRUE,
    is_verified BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- =============================================
-- ANALYSIS JOBS TABLE
-- =============================================
CREATE TABLE IF NOT EXISTS analysis_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'pending',  -- pending, processing, completed, failed
    verdict VARCHAR(20),  -- FAKE, REAL
    confidence DECIMAL(5, 4),  -- 0.0000 to 1.0000
    file_name VARCHAR(255),
    file_size BIGINT,
    processing_time_ms INTEGER,
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP WITH TIME ZONE
);

-- =============================================
-- EXPLANATIONS TABLE (Explainable AI Results)
-- =============================================
CREATE TABLE IF NOT EXISTS explanations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID NOT NULL REFERENCES analysis_jobs(id) ON DELETE CASCADE,
    type VARCHAR(50) NOT NULL,  -- blink_rate, lip_sync, texture, general
    title VARCHAR(255) NOT NULL,
    detail TEXT NOT NULL,
    severity VARCHAR(20) NOT NULL,  -- high, medium, low
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- =============================================
-- VIDEO FEATURES TABLE (Raw Analysis Data)
-- =============================================
CREATE TABLE IF NOT EXISTS video_features (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID NOT NULL REFERENCES analysis_jobs(id) ON DELETE CASCADE,
    blink_rate DECIMAL(6, 2),
    lip_sync_delay DECIMAL(6, 4),
    texture_anomaly DECIMAL(6, 4),
    face_boundary_blur DECIMAL(6, 4),
    temporal_consistency DECIMAL(6, 4),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- =============================================
-- USER STATISTICS TABLE
-- =============================================
CREATE TABLE IF NOT EXISTS user_stats (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID UNIQUE NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    videos_scanned INTEGER DEFAULT 0,
    deepfakes_detected INTEGER DEFAULT 0,
    protection_score DECIMAL(5, 2) DEFAULT 0.00,
    last_scan_at TIMESTAMP WITH TIME ZONE,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- =============================================
-- INDEXES FOR PERFORMANCE
-- =============================================
CREATE INDEX IF NOT EXISTS idx_analysis_jobs_user_id ON analysis_jobs(user_id);
CREATE INDEX IF NOT EXISTS idx_analysis_jobs_status ON analysis_jobs(status);
CREATE INDEX IF NOT EXISTS idx_analysis_jobs_created_at ON analysis_jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_explanations_job_id ON explanations(job_id);
CREATE INDEX IF NOT EXISTS idx_video_features_job_id ON video_features(job_id);

-- =============================================
-- TRIGGER: Auto-update updated_at
-- =============================================
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

CREATE TRIGGER update_users_updated_at
    BEFORE UPDATE ON users
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_user_stats_updated_at
    BEFORE UPDATE ON user_stats
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- =============================================
-- SAMPLE DATA (Optional - for testing)
-- =============================================
-- INSERT INTO users (email, username, hashed_password, is_verified)
-- VALUES ('test@veritas.ai', 'testuser', '$2b$12$hashedpassword', true);
