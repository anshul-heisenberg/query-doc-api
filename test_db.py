import asyncio
from sqlalchemy import select
from app.db.session import async_session_maker
from app.models.models import ProcessingJob

async def main():
    async with async_session_maker() as db:
        res = await db.execute(select(ProcessingJob).order_by(ProcessingJob.created_at.desc()).limit(1))
        job = res.scalar_one()
        print("JOB ERROR:", job.error)

asyncio.run(main())
