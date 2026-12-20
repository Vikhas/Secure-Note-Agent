"""Shared helpers for the eval harness and the security test suite."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2

from backend.auth.gateway import UserContext
from backend.config import get_settings


def admin_connection():
    s = get_settings()
    return psycopg2.connect(
        host=s.APP_DB_HOST, port=s.APP_DB_PORT, dbname=s.APP_DB_NAME,
        user=os.environ.get("POSTGRES_USER", "noteagent"),
        password=os.environ.get("POSTGRES_PASSWORD", "noteagent_secret"),
    )


def load_user_context(email: str) -> UserContext:
    """Build the same UserContext the Auth Gateway would, from the seeded DB."""
    conn = admin_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT user_id, email, full_name, clearance_level, department, is_admin "
        "FROM users WHERE email = %s",
        (email,),
    )
    row = cur.fetchone()
    if row is None:
        raise LookupError(f"user {email} not seeded")
    cur.execute(
        "SELECT r.role_name FROM user_roles ur JOIN roles r ON r.role_id = ur.role_id "
        "WHERE ur.user_id = %s ORDER BY r.role_name",
        (row[0],),
    )
    roles = [r[0] for r in cur.fetchall()]
    cur.close()
    conn.close()
    return UserContext(
        user_id=row[0], email=row[1], full_name=row[2], clearance_level=row[3],
        department=row[4], is_admin=row[5], roles=roles,
    )


def document_labels() -> dict[str, tuple[int, str]]:
    """document_name -> (security_level, owner_role) as stored in the DB."""
    conn = admin_connection()
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT document_name, security_level, owner_role FROM document_chunks")
    out = {r[0]: (r[1], r[2]) for r in cur.fetchall()}
    cur.close()
    conn.close()
    return out


def can_read(ctx: UserContext, level: int, owner_role: str) -> bool:
    """The combined BLP + RBAC predicate the RLS policy is meant to enforce."""
    return level <= ctx.clearance_level and owner_role in ctx.roles
