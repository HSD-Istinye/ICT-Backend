"""
Database Configuration and Connection
"""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import text
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

# Database URL - Update with your pgAdmin credentials
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:password@localhost:5432/veritas_ai"
)

# Create async engine
engine = create_async_engine(
    DATABASE_URL,
    echo=True,  # Set to False in production
    pool_size=5,
    max_overflow=10
)

# Session factory
async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models"""
    pass


async def get_db():
    """Dependency to get database session"""
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    """Initialize database and create tables"""
    async with engine.begin() as conn:
        # Test connection
        await conn.execute(text("SELECT 1"))
        print("✅ Database connection successful!")
        
        # Create all tables
        from database.models import User, AnalysisJob, Explanation, VideoFeature, UserStat
        await conn.run_sync(Base.metadata.create_all)
        print("✅ Database tables created/verified!")


async def close_db():
    """Close database connection"""
    await engine.dispose()
    print("🔌 Database connection closed")
