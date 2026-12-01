from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from chainone_ai.config import get_settings
from chainone_ai.db.models import Base

engine = create_engine(get_settings().database_url, future=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
