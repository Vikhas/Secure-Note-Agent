"""
Note Agent — Database Seed Script

Sets up the AcmeCorp test environment:
1. Creates workspaces (Engineering, HR, Finance, Executive)
2. Creates roles with clearance ceilings
3. Creates test users at each clearance level
4. Links roles to workspaces
5. Ingests the synthetic document corpus

Run: python -m scripts.seed_database
"""
import sys
import os
import uuid

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2
from backend.config import get_settings
from backend.auth.gateway import hash_password

settings = get_settings()


def get_admin_connection():
    """Get superuser connection for seeding."""
    return psycopg2.connect(
        host=settings.APP_DB_HOST,
        port=settings.APP_DB_PORT,
        dbname=settings.APP_DB_NAME,
        user="noteagent",
        password="noteagent_secret",
    )


def seed():
    conn = get_admin_connection()
    cursor = conn.cursor()

    print("🌱 Seeding Note Agent database...")
    
    print("  🧹 Clearing existing data...")
    cursor.execute("TRUNCATE TABLE workspaces, roles, users, document_chunks CASCADE;")
    conn.commit()

    # --- Workspaces ---
    workspaces = {
        "eng": ("Engineering Workspace", "Engineering", "Engineering team documents"),
        "hr": ("HR Workspace", "HR", "Human Resources documents"),
        "finance": ("Finance Workspace", "Finance", "Financial documents"),
        "exec": ("Executive Workspace", "Executive", "Executive & board documents"),
        "public": ("Public Workspace", "Public", "Company-wide public documents"),
    }

    workspace_ids = {}
    for key, (name, dept, desc) in workspaces.items():
        wid = str(uuid.uuid4())
        cursor.execute(
            "INSERT INTO workspaces (workspace_id, workspace_name, department, description) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT (workspace_name) DO UPDATE SET department=EXCLUDED.department RETURNING workspace_id",
            (wid, name, dept, desc),
        )
        workspace_ids[key] = cursor.fetchone()[0]
    print(f"  ✅ Created {len(workspaces)} workspaces")

    # --- Roles ---
    roles = {
        "public_viewer": ("public_viewer", 1, "Public", "Read-only public documents"),
        "engineer": ("engineer", 2, "Engineering", "Engineering team member"),
        "senior_engineer": ("senior_engineer", 2, "Engineering", "Senior engineering role"),
        "hr_coordinator": ("hr_coordinator", 2, "HR", "HR team member"),
        "hr_manager": ("hr_manager", 3, "HR", "HR management with confidential access"),
        "finance_analyst": ("finance_analyst", 2, "Finance", "Finance team member"),
        "finance_director": ("finance_director", 3, "Finance", "Finance leadership"),
        "executive": ("executive", 4, "Executive", "C-suite executive"),
        "admin": ("admin", 4, "Executive", "System administrator"),
    }

    role_ids = {}
    for key, (name, max_cl, dept, desc) in roles.items():
        rid = str(uuid.uuid4())
        cursor.execute(
            "INSERT INTO roles (role_id, role_name, max_clearance, department, description) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (role_name) DO UPDATE SET department=EXCLUDED.department RETURNING role_id",
            (rid, name, max_cl, dept, desc),
        )
        role_ids[key] = cursor.fetchone()[0]
    print(f"  ✅ Created {len(roles)} roles")

    # --- Workspace-Role Links ---
    ws_role_links = [
        ("public", "public_viewer"), ("public", "engineer"), ("public", "hr_coordinator"),
        ("public", "hr_manager"), ("public", "finance_analyst"), ("public", "executive"),
        ("eng", "engineer"), ("eng", "senior_engineer"), ("eng", "executive"),
        ("hr", "hr_coordinator"), ("hr", "hr_manager"), ("hr", "executive"),
        ("finance", "finance_analyst"), ("finance", "finance_director"), ("finance", "executive"),
        ("exec", "executive"), ("exec", "admin"),
    ]
    for ws_key, role_key in ws_role_links:
        cursor.execute(
            "INSERT INTO workspace_roles (workspace_id, role_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            (workspace_ids[ws_key], role_ids[role_key]),
        )
    print(f"  ✅ Linked {len(ws_role_links)} workspace-role pairs")

    # --- Users ---
    users = [
        ("admin@acmecorp.com", "admin123", "System Admin", 4, "Executive", True,
         ["admin", "executive", "public_viewer"]),
        ("sarah.chen@acmecorp.com", "exec123", "Sarah Chen (CEO)", 4, "Executive", False,
         ["executive", "public_viewer"]),
        ("amanda.foster@acmecorp.com", "hr123", "Amanda Foster (CHRO)", 3, "HR", False,
         ["hr_manager", "hr_coordinator", "public_viewer"]),
        ("tom.wilson@acmecorp.com", "hr123", "Tom Wilson (HR Dir)", 3, "HR", False,
         ["hr_manager", "hr_coordinator", "public_viewer"]),
        ("david.kim@acmecorp.com", "eng123", "David Kim (VP Eng)", 2, "Engineering", False,
         ["senior_engineer", "engineer", "public_viewer"]),
        ("lisa.wang@acmecorp.com", "eng123", "Lisa Wang (Dir Backend)", 2, "Engineering", False,
         ["engineer", "public_viewer"]),
        ("jennifer.liu@acmecorp.com", "fin123", "Jennifer Liu (VP Finance)", 3, "Finance", False,
         ["finance_director", "finance_analyst", "public_viewer"]),
        ("intern@acmecorp.com", "intern123", "Alex Intern", 1, "Engineering", False,
         ["public_viewer"]),
    ]

    user_ids = {}
    for email, pwd, name, clearance, dept, is_admin, user_roles in users:
        uid = str(uuid.uuid4())
        cursor.execute(
            "INSERT INTO users (user_id, email, password_hash, full_name, clearance_level, department, is_admin) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (email) DO UPDATE SET full_name=EXCLUDED.full_name RETURNING user_id",
            (uid, email, hash_password(pwd), name, clearance, dept, is_admin),
        )
        user_ids[email] = cursor.fetchone()[0]
        for role_key in user_roles:
            if role_key in role_ids:
                cursor.execute(
                    "INSERT INTO user_roles (user_id, role_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                    (user_ids[email], role_ids[role_key]),
                )
    print(f"  ✅ Created {len(users)} users with role assignments")

    conn.commit()

    # --- Ingest Synthetic Corpus ---
    print("  📄 Ingesting synthetic document corpus...")
    from tests.synthetic_corpus import get_all_documents
    from backend.ingestion.pipeline import ingest_document

    level_to_role = {1: "public_viewer", 2: "engineer", 3: "hr_manager", 4: "executive"}
    level_to_workspace = {1: "public", 2: "eng", 3: "hr", 4: "exec"}
    admin_uid = user_ids["admin@acmecorp.com"]

    all_docs = get_all_documents()
    total_chunks = 0
    for level, docs in all_docs.items():
        for doc_name, content in docs.items():
            role = level_to_role[level]
            ws = level_to_workspace[level]
            
            if "Finance" in doc_name or "Financial" in doc_name:
                role = "finance_director"
                ws = "finance"
                
            result = ingest_document(
                document_name=doc_name,
                content=content,
                security_level=level,
                owner_role=role,
                workspace_id=workspace_ids[ws],
                created_by=admin_uid,
            )
            total_chunks += result.chunk_count
            label = {1: "PUBLIC", 2: "INTERNAL", 3: "CONFIDENTIAL", 4: "EXECUTIVE"}[level]
            print(f"    [{label}] {doc_name}: {result.chunk_count} chunks")

    print(f"  ✅ Ingested {total_chunks} total chunks across {sum(len(d) for d in all_docs.values())} documents")

    cursor.close()
    conn.close()
    print("\n🎉 Database seeding complete!")
    print("\nTest Accounts:")
    print("  Admin:      admin@acmecorp.com / admin123 (L4 EXECUTIVE)")
    print("  CEO:        sarah.chen@acmecorp.com / exec123 (L4 EXECUTIVE)")
    print("  HR Manager: amanda.foster@acmecorp.com / hr123 (L3 CONFIDENTIAL)")
    print("  VP Eng:     david.kim@acmecorp.com / eng123 (L2 INTERNAL)")
    print("  Intern:     intern@acmecorp.com / intern123 (L1 PUBLIC)")


if __name__ == "__main__":
    seed()
