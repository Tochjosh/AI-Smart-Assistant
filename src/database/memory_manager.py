from uuid import UUID
from datetime import datetime
import streamlit as st

from database.models import Chat, Thread
from database.database_engine import get_session_context


class DBMemoryManager:
    """Manages database operations for chat threads and messages."""

    @staticmethod
    def _to_string_id(thread_id: UUID | str) -> str:
        """Convert UUID to string if needed."""
        return str(thread_id) if isinstance(thread_id, UUID) else thread_id

    def load_thread_messages(self, thread_id: UUID | str) -> None:
        """Retrieve previous messages as LLM conversation history."""
        thread_id = self._to_string_id(thread_id)

        with get_session_context() as session:
            chats = (
                session.query(Chat)
                .filter(Chat.thread_id == thread_id)
                .order_by(Chat.created_at)
                .all()
            )

            st.session_state.messages = [
                {
                    "role": "user" if msg.is_human else "assistant",
                    "content": msg.content,
                }
                for msg in chats
                if msg.is_human or msg.is_ai
            ]
    @staticmethod
    def load_threads(offset: int = 0, limit: int = 10) -> list[dict]:
        """Return a list of threads sorted by recent activity."""
        with get_session_context() as session:
            threads = (
                session.query(Thread.id, Thread.title)
                .order_by(Thread.updated_at.desc())
                .offset(offset)
                .limit(limit)
                .all()
            )

            return [
                {"id": thread.id, "title": thread.title} for thread in threads
            ]

    def save_context(self, human: str, ai: str, thread_id: UUID | str) -> None:
        """Save a chat exchange and update thread metadata."""
        thread_id = self._to_string_id(thread_id)

        with get_session_context() as session:
            thread = session.get(Thread, thread_id)

            # Create a thread if it doesn't exist
            if not thread:
                safe_title = human[:40] + ("..." if len(human) > 40 else "")
                safe_title = safe_title[0].upper() + safe_title[1:]
                now = datetime.now()

                thread = Thread(
                    id=thread_id,
                    title=safe_title,
                    created_at=now,
                    updated_at=now,
                )
                session.add(thread)
                session.flush()  # Ensure a thread exists before adding chats

            # Add chat messages
            session.add_all(
                [
                    Chat(thread_id=thread_id, content=human, is_human=True),
                    Chat(thread_id=thread_id, content=ai, is_ai=True),
                ]
            )

            # Update thread timestamp
            thread.updated_at = datetime.now()

            # Store as string in the session state
            st.session_state.thread_id = thread_id

    def delete_thread(self, thread_id: UUID | str) -> bool:
        """Delete a thread and all its associated chats.

        Returns:
            bool: True if the thread was deleted, False if not found
        """
        thread_id = self._to_string_id(thread_id)

        with get_session_context() as session:
            thread = session.get(Thread, thread_id)

            if not thread:
                return False

            # Delete thread (cascade will handle chats)
            session.delete(thread)

            return True

    @staticmethod
    def get_thread_count() -> int:
        """Get the total number of threads."""
        with get_session_context() as session:
            return session.query(Thread).count()

    @staticmethod
    def search_threads(query: str, limit: int = 10) -> list[dict]:
        """Search threads by title."""
        with get_session_context() as session:
            threads = (
                session.query(Thread.id, Thread.title)
                .filter(Thread.title.ilike(f"%{query}%"))
                .order_by(Thread.updated_at.desc())
                .limit(limit)
                .all()
            )

            return [
                {"id": thread.id, "title": thread.title} for thread in threads
            ]
