import streamlit as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from contextlib import contextmanager

# Import models to ensure they're registered
from database.models import Base, Thread, Chat

DATABASE_URL = st.secrets["local_db"]["url"]


@st.cache_resource
def get_engine():
    """Return a cached SQLAlchemy engine (safe for Streamlit reloads)."""
    return create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        echo=False
    )


@st.cache_resource
def initialize_database():
    """Create DB tables once — prevents duplicate model registration."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    return True


def get_session() -> Session:
    """Provide a fresh safe DB session."""
    initialize_database()
    engine = get_engine()
    return Session(engine)


@contextmanager
def get_session_context():
    """Provide a safe DB session with automatic cleanup."""
    initialize_database()
    engine = get_engine()
    session = Session(engine)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
