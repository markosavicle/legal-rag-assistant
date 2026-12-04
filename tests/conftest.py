from dataclasses import replace

import psycopg
import pytest
from psycopg import conninfo

from app import db
from app.config import settings

TEST_DATABASE = "legal_rag_test"


@pytest.fixture(scope="session")
def database():
    """A fresh database for tests that write, dropped and re-created on every run, so they never
    touch the documents indexed in the main one. app.db connects to it for the whole session."""
    try:
        admin = psycopg.connect(settings.database_url, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("database not available")
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DATABASE}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(db, "settings", replace(settings, database_url=conninfo.make_conninfo(
            settings.database_url, dbname=TEST_DATABASE)))
        db.init_db()
        yield
