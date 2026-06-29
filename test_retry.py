import asyncio
import uuid
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from app.workers.processing_worker import run_processing_pipeline
from app.core.config import get_settings

settings = get_settings()
engine = create_async_engine(settings.database_url)
async_session_factory = async_sessionmaker(engine, expire_on_commit=False)

async def main():
    doc_id = uuid.UUID('7e980a0d-39fc-4fc7-b050-eea382d6f871')
    await run_processing_pipeline(doc_id, async_session_factory)

if __name__ == "__main__":
    asyncio.run(main())
