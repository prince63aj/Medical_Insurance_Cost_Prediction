"""Optional API prediction history. Only explicit output fields are persisted."""
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, select
from sqlalchemy.engine import make_url

records = Table(
    "prediction_history", MetaData(),
    Column("prediction_id", String(36), primary_key=True),
    Column("created_utc", String(40), nullable=False, index=True),
    Column("model_version", String(64), nullable=False),
    Column("estimate_cents", Integer, nullable=False),
)


def open_history(url):
    parsed = make_url(url)
    if parsed.drivername == "postgresql":
        parsed = parsed.set(drivername="postgresql+psycopg")
    if parsed.drivername not in {"postgresql+psycopg", "sqlite"}:
        raise ValueError("Use a PostgreSQL or SQLite database URL.")
    engine = create_engine(parsed, pool_pre_ping=True, hide_parameters=True)
    try:
        records.metadata.create_all(engine)
    except Exception:
        engine.dispose()
        raise
    return engine


def check_history(engine):
    with engine.connect() as connection:
        connection.execute(select(records).limit(0))


def record(engine, model_version, estimate):
    prediction_id = str(uuid4())
    with engine.begin() as connection:
        connection.execute(records.insert().values(
            prediction_id=prediction_id,
            created_utc=datetime.now(timezone.utc).isoformat(),
            model_version=model_version,
            estimate_cents=round(estimate * 100),
        ))
    return prediction_id


def lookup(engine, prediction_id):
    with engine.connect() as connection:
        row = connection.execute(
            select(records).where(records.c.prediction_id == str(prediction_id))
        ).mappings().one_or_none()
    if row is None:
        return None
    return dict(prediction_id=row.prediction_id, created_utc=row.created_utc,
                model_version=row.model_version, estimate_usd=row.estimate_cents / 100)
