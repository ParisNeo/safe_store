
import json

from safe_store.store import SafeStore


def test_store_config_refreshed_on_explicit_kwargs(tmp_path):
    """Reopening an existing store with an explicit chunk_size must refresh the
    persisted `store_config` metadata (it used to stay frozen at first-creation
    values)."""
    db = tmp_path / "cfg.db"

    s1 = SafeStore(db_path=db, vectorizer_name="tf_idf", chunk_size=1024, chunking_strategy="structure")
    s1.close()

    # Reopen with an explicit NEW chunk_size.
    s2 = SafeStore(db_path=db, vectorizer_name="tf_idf", chunk_size=512)
    try:
        assert s2.chunk_size == 512
        raw = s2.conn.execute(
            "SELECT value FROM store_metadata WHERE key='store_config'"
        ).fetchone()
        cfg = json.loads(raw[0])
        assert cfg["chunk_size"] == 512, "store_config not refreshed after explicit chunk_size"
        # Other persisted values are preserved.
        assert cfg["chunking_strategy"] == "structure"
    finally:
        s2.close()

    # Reopening WITHOUT explicit kwargs inherits the persisted value.
    s3 = SafeStore(db_path=db, vectorizer_name="tf_idf")
    try:
        assert s3.chunk_size == 512
    finally:
        s3.close()
