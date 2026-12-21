import sqlite3
import json
import base64
from pathlib import Path
import hashlib
import threading
import sys
import time
from typing import Optional, List, Dict, Any, Union, Literal, ContextManager, Callable
import tempfile
from contextlib import contextmanager

from filelock import FileLock, Timeout
import numpy as np

from safe_store.core import db
from safe_store.security.encryption import Encryptor
from safe_store.core.exceptions import (
    DatabaseError, FileHandlingError, ParsingError, ConfigurationError,
    VectorizationError, QueryError, ConcurrencyError, SafeStoreError, EncryptionError
)
from safe_store.indexing import parser, chunking
from safe_store.indexing.chunking import DocMetadataMode
from safe_store.indexing.page_index import PageIndex
from safe_store.search import similarity
from safe_store.search.bm25 import BM25Retriever
from safe_store.search.fusion import reciprocal_rank_fusion
from safe_store.search.reconstruction import reconstruct_overlapping_chunks
from safe_store.search.clustering import DocumentClusterer
from .datalake.viewer import DatalakeViewer
from safe_store.vectorization.manager import VectorizationManager
from safe_store.vectorization.base import BaseVectorizer
from safe_store.vectorization.utils import load_vectorizer_module
from safe_store.processing.text_cleaning import get_cleaner
from safe_store.processing.tokenizers import get_tokenizer
from enum import IntEnum
from ascii_colors import ASCIIColors

try:
    from ascii_colors import LogLevel as _ASCIILogLevel
    LogLevel = _ASCIILogLevel
except (ImportError, AttributeError):
    class LogLevel(IntEnum):
        DEBUG = 10
        INFO = 20
        WARNING = 30
        ERROR = 40
        CRITICAL = 50

DEFAULT_LOCK_TIMEOUT: int = 60
TEMP_FILE_DB_INDICATOR = ":tempfile:"
IN_MEMORY_DB_INDICATOR = ":memory:"


def _is_in_memory_path(path: Union[str, Path, None]) -> bool:
    """Determines if a path represents an in-memory database across platforms."""
    if path is None:
        return True
    s = str(path).strip().lower()
    return (
        s in (IN_MEMORY_DB_INDICATOR, "memory", ":memory:")
        or s.endswith(":memory:")
        or getattr(path, "name", "") == ":memory:"
    )


def _is_tempfile_path(path: Union[str, Path, None]) -> bool:
    """Determines if a path represents a temporary file database indicator."""
    if path is None:
        return False
    s = str(path).strip().lower()
    return (
        s in (TEMP_FILE_DB_INDICATOR, "tempfile", ":tempfile:")
        or s.endswith(":tempfile:")
        or getattr(path, "name", "") == ":tempfile:"
    )


def _log_init_timing(label: str, started: float) -> None:
    """Emit a precise elapsed-time line for a SafeStore construction phase.

    Diagnostic instrumentation: attributes any startup delay to a specific
    phase (schema init, vectorizer construction, file-lock acquisition,
    verification) instead of leaving it opaque.
    """
    elapsed_ms = (time.monotonic() - started) * 1000.0
    ASCIIColors.info(f"[SafeStore timing] {label}: {elapsed_ms:.1f} ms")


class SafeStore:
    """
    Manages a local vector store with a single, fixed vectorizer and chunking strategy.
    Supports dense vector similarity, lexical BM25 search, and tri-modal hybrid retrieval.
    """
    DEFAULT_VECTORIZER_NAME: str = "st"
    DEFAULT_VECTORIZER_CONFIG: Dict[str, Any] = {"model": "all-MiniLM-L6-v2"}

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = "safe_store.db",
        vectorizer_name: Optional[str] = None,
        vectorizer_config: Optional[Dict[str, Any]] = None,
        custom_vectorizers_path: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        chunking_strategy: Optional[Literal['character', 'token', 'paragraph', 'semantic', 'recursive', 'structure', 'markdown', 'contextual', 'late']] = None,
        custom_tokenizer: Optional[Dict[str, Any]] = None,
        expand_before: Optional[int] = None,
        expand_after: Optional[int] = None,
        text_cleaner: Optional[Union[str, Callable[[str], str]]] = None,
        remove_line_returns: bool = False,
        context_enricher: Optional[Callable[[str, str], str]] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        log_level: LogLevel = LogLevel.INFO,
        lock_timeout: int = DEFAULT_LOCK_TIMEOUT,
        encryption_key: Optional[str] = None,
        cache_folder: Optional[str] = None,
        use_shared_server: Optional[bool] = None,
        shared_vectorizer: Optional[bool] = None,
        chunking_kwargs: Optional[Dict[str, Any]] = None,
        llm_generator: Optional[Callable[..., str]] = None,
        llm_callable: Optional[Callable[..., str]] = None,
        lollms_client: Optional[Any] = None
    ):
        ASCIIColors.set_log_level(log_level)

        explicit_kwargs = {}
        if vectorizer_name is not None: explicit_kwargs['vectorizer_name'] = vectorizer_name
        if vectorizer_config is not None: explicit_kwargs['vectorizer_config'] = vectorizer_config
        if chunk_size is not None: explicit_kwargs['chunk_size'] = chunk_size
        if chunk_overlap is not None: explicit_kwargs['chunk_overlap'] = chunk_overlap
        if chunking_strategy is not None: explicit_kwargs['chunking_strategy'] = chunking_strategy
        if custom_tokenizer is not None: explicit_kwargs['custom_tokenizer'] = custom_tokenizer
        if expand_before is not None: explicit_kwargs['expand_before'] = expand_before
        if expand_after is not None: explicit_kwargs['expand_after'] = expand_after
        if text_cleaner is not None: explicit_kwargs['text_cleaner'] = text_cleaner
        if remove_line_returns: explicit_kwargs['remove_line_returns'] = remove_line_returns
        if name is not None: explicit_kwargs['name'] = name
        if description is not None: explicit_kwargs['description'] = description
        if metadata is not None: explicit_kwargs['metadata'] = metadata
        if chunking_kwargs is not None: explicit_kwargs['chunking_kwargs'] = chunking_kwargs

        if _is_in_memory_path(db_path):
            db_path = IN_MEMORY_DB_INDICATOR
        elif _is_tempfile_path(db_path):
            db_path = TEMP_FILE_DB_INDICATOR

        db_path_input_str = str(db_path).lower()
        stored_config: Dict[str, Any] = {}

        if not _is_in_memory_path(db_path) and not _is_tempfile_path(db_path):
            db_path_resolved = str(Path(db_path).resolve())
            if Path(db_path_resolved).exists():
                try:
                    conn = db.connect_db(db_path_resolved)
                    try:
                        raw_config = db.get_store_metadata(conn, "store_config")
                        if raw_config: stored_config = json.loads(raw_config)
                    except Exception: pass
                    finally: conn.close()
                except Exception: pass

        merged_config = {**stored_config, **explicit_kwargs}

        # Handle top-level shared server flags
        is_shared = (
            use_shared_server
            if use_shared_server is not None
            else (shared_vectorizer if shared_vectorizer is not None else False)
        )

        self.vectorizer_name = merged_config.get('vectorizer_name', 'st')
        self.vectorizer_config = dict(merged_config.get('vectorizer_config', self.DEFAULT_VECTORIZER_CONFIG if self.vectorizer_name == self.DEFAULT_VECTORIZER_NAME else {}))

        if is_shared:
            self.vectorizer_config["use_shared_server"] = True
        self.chunk_size = merged_config.get('chunk_size', 2048)
        self.chunk_overlap = merged_config.get('chunk_overlap', 50)
        self.chunking_strategy = merged_config.get('chunking_strategy', 'token')
        self.custom_tokenizer = merged_config.get('custom_tokenizer', None)
        self.expand_before = merged_config.get('expand_before', 0)
        self.expand_after = merged_config.get('expand_after', 0)
        self.remove_line_returns = merged_config.get('remove_line_returns', False)
        self.context_enricher = context_enricher
        self.text_cleaner_name = merged_config.get('text_cleaner', 'basic')
        self.text_cleaner = get_cleaner(self.text_cleaner_name, remove_line_returns=self.remove_line_returns)
        self.chunking_kwargs = merged_config.get('chunking_kwargs', {})

        self.name = merged_config.get('name', name)
        self.description = merged_config.get('description', description)
        self.metadata = merged_config.get('metadata', metadata)
        self.lock_timeout = lock_timeout

        # Remember which config keys the caller explicitly passed to __init__, so
        # `_load_or_initialize_store_properties` can refresh the persisted
        # `store_config` metadata (otherwise it stays frozen at first-creation
        # values even after a caller opens the store with a new chunk_size, etc.).
        self._explicit_config_overrides: Dict[str, Any] = dict(explicit_kwargs)

        self._is_in_memory: bool = False
        self._is_temp_file_db: bool = False
        self._temp_db_actual_path: Optional[str] = None
        self._file_lock: Optional[FileLock] = None

        # Resolve LLM generator callable or client instance
        from safe_store.graph.graph_store import wrap_llm_callable
        active_llm = llm_generator or llm_callable or lollms_client
        self.llm_generator: Optional[Callable[..., str]] = wrap_llm_callable(active_llm)
        self.lollms_client: Optional[Any] = lollms_client

        self._setup_paths_and_locks(db_path)

        self.conn: Optional[sqlite3.Connection] = None
        self._is_closed: bool = True
        self.vectorizer_manager = VectorizationManager(
            cache_folder=cache_folder,
            custom_vectorizers_path=custom_vectorizers_path
        )
        self._file_hasher = hashlib.sha256
        self.encryptor = Encryptor(encryption_key)
        self._instance_lock = threading.RLock()
        self.vectorizer: BaseVectorizer
        self.tokenizer_for_chunking: Optional[Any] = None
        self._page_index: Optional[PageIndex] = None
        self._datalake_viewer: Optional[DatalakeViewer] = None
        self._clusterer: Optional[DocumentClusterer] = None
        self._graph_store: Optional[Any] = None

        try:
            _t = time.monotonic()
            self._connect_and_initialize()
            _log_init_timing("_connect_and_initialize (schema + properties)", _t)

            _t = time.monotonic()
            self._initialize_and_verify_vectorizer()
            _log_init_timing("_initialize_and_verify_vectorizer (total)", _t)
        except Exception as e:
            if self.conn:
                try:
                    self.conn.close()
                except Exception:
                    pass
                self.conn = None
            self._is_closed = True
            self._manual_cleanup_temp_files_on_error()
            raise e

    @classmethod
    def open(cls, db_path: Union[str, Path], **kwargs) -> "SafeStore":
        return cls.from_db(db_path, **kwargs)

    @classmethod
    def from_db(cls, db_path: Union[str, Path], **kwargs) -> "SafeStore":
        return cls(db_path=db_path, **kwargs)

    @staticmethod
    def read_vectorizer_identity(
        db_path: Union[str, Path],
    ) -> Optional[Dict[str, Any]]:
        """
        Read the vectorizer identity recorded inside an existing SafeStore DB.

        Returns ``{"vectorizer_name": str, "vectorizer_config": dict}`` if the DB
        exists and carries a ``store_metadata['vectorizer_info']`` row, else
        ``None``. This is a *pure* metadata read:

        - No `SafeStore` instance is constructed.
        - No vectorizer is imported, instantiated, or its weights loaded.
        - No lock is acquired; opens the DB read-only via URI mode so a WAL-mode
          DB is not modified, and closes it immediately.

        Used by ``SafeStore.from_db_auto`` (and any caller needing to inspect a
        DB's vectorizer before opening) — eliminates the classic
        ``ConfigurationError: incompatible vectorizer`` when a caller guesses
        the wrong vectorizer for an existing DB.
        """
        if _is_in_memory_path(db_path) or _is_tempfile_path(db_path):
            return None
        path = Path(db_path)
        if not path.exists():
            return None
        conn: Optional[sqlite3.Connection] = None
        try:
            # mode=ro: never mutate the file, never create a -journal we could
            # leave behind. Missing file → sqlite3 raises; we already checked.
            conn = sqlite3.connect(
                f"file:{path.as_posix()}?mode=ro",
                uri=True,
                detect_types=sqlite3.PARSE_DECLTYPES,
            )
            raw = db.get_store_metadata(conn, "vectorizer_info")
            if not raw:
                return None
            info = json.loads(raw)
            if not isinstance(info, dict):
                return None
            stored_unique = info.get("unique_name", "") or ""
            vectorizer_name = (
                info.get("vectorizer_name")
                or info.get("name")
                or (stored_unique.split(":", 1)[0] if ":" in stored_unique else "")
            )
            vectorizer_config = info.get("vectorizer_config")
            if vectorizer_config is None and ":" in stored_unique:
                try:
                    vectorizer_config = json.loads(stored_unique.split(":", 1)[1])
                except (ValueError, TypeError):
                    vectorizer_config = {}
            if not vectorizer_name:
                return None
            return {
                "vectorizer_name": vectorizer_name,
                "vectorizer_config": vectorizer_config or {},
            }
        except (sqlite3.Error, OSError, ValueError):
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    @classmethod
    def from_db_auto(cls, db_path: Union[str, Path], **kwargs) -> "SafeStore":
        """
        Open an existing SafeStore DB using *its own* recorded vectorizer.

        For an existing DB, the stored ``vectorizer_info`` identity overrides
        any caller-supplied ``vectorizer_name`` / ``vectorizer_config`` — so
        reopening a DB whose vectorizer differs from the app default never
        raises ``ConfigurationError: incompatible vectorizer``.

        For a new / in-memory / temp DB (no stored record), the caller's
        ``vectorizer_name`` / ``vectorizer_config`` are used unchanged — i.e.
        the first-open path behaves exactly like ``SafeStore(...)``.

        Drop-in replacement for ``SafeStore(**kwargs)`` on inspection /
        reopen paths. Callers that need strict mismatch detection (e.g. a
        reactive migration tool) should continue using the plain constructor.
        """
        stored = cls.read_vectorizer_identity(db_path)
        if stored is not None:
            kwargs["vectorizer_name"] = stored["vectorizer_name"]
            kwargs["vectorizer_config"] = stored["vectorizer_config"]
        return cls(db_path=db_path, **kwargs)

    def set_llm_generator(self, generator: Callable[..., str]) -> None:
        """
        Sets or updates the custom LLM generator callable.
        Propagates to any active GraphStore instance attached to this store.
        """
        from safe_store.graph.graph_store import wrap_llm_callable
        self.llm_generator = wrap_llm_callable(generator)
        if self._graph_store is not None and hasattr(self._graph_store, "set_llm_generator"):
            self._graph_store.set_llm_generator(generator)

    def set_lollms_client(self, client: Any) -> None:
        """Sets or updates the custom LollmsClient instance to be used for generation."""
        self.lollms_client = client
        self.set_llm_generator(client)
        if self._graph_store is not None and hasattr(self._graph_store, "set_lollms_client"):
            self._graph_store.set_lollms_client(client)

    @property
    def graph(self) -> Any:
        """Returns or initializes a GraphStore attached to this SafeStore using the configured llm_generator."""
        if self._graph_store is None:
            from safe_store.graph.graph_store import GraphStore
            self._graph_store = GraphStore(store=self, llm_generator=self.llm_generator, lollms_client=self.lollms_client)
        return self._graph_store

    def get_graph_store(
        self,
        llm_generator: Optional[Callable[..., str]] = None,
        llm_callable: Optional[Callable[..., str]] = None,
        lollms_client: Optional[Any] = None,
        llm_executor_callback: Optional[Callable[[str], str]] = None,
        ontology: Optional[Union[Dict[str, Any], str]] = None,
        **kwargs
    ) -> Any:
        """Returns or initializes a GraphStore, prioritizing an explicitly passed llm_generator."""
        from safe_store.graph.graph_store import GraphStore
        chosen_gen = llm_generator or llm_callable or llm_executor_callback or self.llm_generator
        effective_client = lollms_client if lollms_client is not None else self.lollms_client

        if self._graph_store is None:
            self._graph_store = GraphStore(
                store=self,
                llm_generator=chosen_gen,
                lollms_client=effective_client,
                ontology=ontology,
                **kwargs
            )
        else:
            if chosen_gen is not None and hasattr(self._graph_store, "set_llm_generator"):
                self._graph_store.set_llm_generator(chosen_gen)
            elif effective_client is not None and hasattr(self._graph_store, "set_lollms_client"):
                self._graph_store.set_lollms_client(effective_client)
            if ontology is not None:
                self._graph_store.ontology = ontology
        return self._graph_store

    def _setup_paths_and_locks(self, db_path):
        if _is_in_memory_path(db_path):
            self.db_path = IN_MEMORY_DB_INDICATOR
            self._is_in_memory = True
            self.lock_path = None
            self._file_lock = None
        elif _is_tempfile_path(db_path):
            tmp_f = tempfile.NamedTemporaryFile(suffix=".db", prefix="safestore_temp_", delete=False)
            self.db_path = self._temp_db_actual_path = tmp_f.name
            self._is_temp_file_db = True
            db_file_obj = Path(self.db_path)
            self.lock_path = str(db_file_obj.parent / f"{db_file_obj.name}.lock")
            self._file_lock = FileLock(self.lock_path, timeout=self.lock_timeout)
        else:
            self.db_path = str(Path(db_path).resolve())
            db_file_obj = Path(self.db_path)
            db_file_obj.parent.mkdir(parents=True, exist_ok=True)
            self.lock_path = str(db_file_obj.parent / f"{db_file_obj.name}.lock")
            self._file_lock = FileLock(self.lock_path, timeout=self.lock_timeout)
            
        self._cleanup_stale_locks()
        if self.name is None:
            self.name = "in_memory_store" if self._is_in_memory else Path(self.db_path).stem

    @classmethod
    def list_available_vectorizers(cls, custom_vectorizers_path: Optional[str] = None) -> List[Dict[str, Any]]:
        manager = VectorizationManager(custom_vectorizers_path=custom_vectorizers_path)
        return manager.list_vectorizers()

    def shutdown_shared_server(self, port: Optional[int] = None, host: Optional[str] = None) -> bool:
        """
        Sends the special command to shut down the shared model server daemon.
        Safe to call in multi-user/multi-process deployments when retiring the service.
        """
        from safe_store.vectorization.methods.sentense_transformer import STVectorizer

        target_port = port or int(self.vectorizer_config.get("port", 8765))
        target_host = host or str(self.vectorizer_config.get("host", "127.0.0.1"))
        return STVectorizer.stop_shared_server(port=target_port, host=target_host)

    @classmethod
    def shutdown_shared_vectorizer(cls, port: int = 8765, host: str = "127.0.0.1") -> bool:
        """Class method to command a background shared model server to terminate."""
        from safe_store.vectorization.methods.sentense_transformer import STVectorizer
        return STVectorizer.stop_shared_server(port=port, host=host)

    @classmethod
    def list_models(cls, vectorizer_name: str, custom_vectorizers_path: Optional[str] = None, **kwargs) -> List[str]:
        try:
            module = load_vectorizer_module(vectorizer_name, custom_vectorizers_path)
            VectorizerClass = getattr(module, module.class_name, None) if hasattr(module, 'class_name') else None
            if VectorizerClass and issubclass(VectorizerClass, BaseVectorizer) and hasattr(VectorizerClass, 'list_models'):
                return VectorizerClass.list_models(**kwargs)
            return []
        except Exception as e:
            raise SafeStoreError(f"Error listing models for '{vectorizer_name}': {e}") from e

    def _cleanup_stale_locks(self):
        if self._file_lock and self.lock_path and Path(self.lock_path).exists():
            try:
                self._file_lock.acquire(timeout=0.01)
                self._file_lock.release()
                Path(self.lock_path).unlink(missing_ok=True)
            except Exception:
                pass

    def _initialize_and_verify_vectorizer(self):
        # ── FAST-FAIL GUARD ────────────────────────────────────────────────
        # Read the DB's stored vectorizer identity FIRST, before constructing
        # (and fully loading) any vectorizer. Constructing an ONNX /
        # sentence-transformers vectorizer downloads or materializes model
        # weights (multi-second cost on cold cache); if the DB was indexed
        # with a different vectorizer, `_assert_vectorizer_compatibility`
        # is guaranteed to reject the instance right after — so constructing
        # the vectorizer first wastes the entire load on an open that is
        # doomed. On the inspection path used by `data_view`
        # (StoreDetailsWorker), this happened on EVERY panel refresh.
        #
        # The check below raises `ConfigurationError` with the exact same
        # message as the post-construction path, so error semantics are
        # unchanged — only the ordering is improved.
        preview_stored = self._read_stored_vectorizer_info()
        if preview_stored is not None:
            preview_stored_dict = json.loads(preview_stored)
            preview_unique = self.vectorizer_manager._create_unique_name(
                self.vectorizer_name, self.vectorizer_config
            )
            stored_unique = preview_stored_dict.get("unique_name", "")
            stored_vec_name = (
                preview_stored_dict.get("vectorizer_name")
                or preview_stored_dict.get("name")
                or stored_unique.split(":")[0]
            )
            stored_config = preview_stored_dict.get("vectorizer_config")
            if stored_config is None and ":" in stored_unique:
                try:
                    stored_config = json.loads(stored_unique.split(":", 1)[1])
                except Exception:
                    stored_config = {}
            stored_semantic_id = self.vectorizer_manager._create_unique_name(
                stored_vec_name, stored_config
            )
            if stored_semantic_id != preview_unique:
                raise ConfigurationError(
                    f"Database at '{self.db_path}' has an incompatible vectorizer: "
                    f"'{preview_stored_dict.get('unique_name')}'. "
                    f"This instance is configured with '{preview_unique}'."
                )
        # ──────────────────────────────────────────────────────────────────

        t0 = time.monotonic()
        self.vectorizer = self.vectorizer_manager.get_vectorizer(self.vectorizer_name, self.vectorizer_config)
        _log_init_timing(f"get_vectorizer('{self.vectorizer_name}')", t0)

        if self.chunking_strategy in ['token', 'paragraph', 'semantic', 'recursive']:
            # Only resolve a tokenizer that is already cheap and local (native to the
            # vectorizer). Defer the tiktoken / custom-tokenizer path to first use:
            # `tiktoken.get_encoding("cl100k_base")` can trigger an HTTPS download and
            # a multi-second regex init on Windows, which must never block store init.
            t_tok = time.monotonic()
            native_tokenizer = (
                self.vectorizer.get_tokenizer()
                if hasattr(self.vectorizer, "get_tokenizer")
                else None
            )
            if native_tokenizer is not None:
                self.tokenizer_for_chunking = native_tokenizer
            elif self.custom_tokenizer is not None:
                self.tokenizer_for_chunking = get_tokenizer(self.custom_tokenizer)
            # else: leave None — resolved lazily by _ensure_chunking_tokenizer()
            _log_init_timing("chunking tokenizer resolution", t_tok)

        t_verify = time.monotonic()
        self._verify_vectorizer_compatibility_body()
        _log_init_timing("verify vectorizer compatibility", t_verify)

        ASCIIColors.success(f"SafeStore is ready with vectorizer '{self.vectorizer_name}'.")

    def _read_stored_vectorizer_info(self) -> Optional[str]:
        """Return the raw stored `vectorizer_info` JSON, or None if absent.

        This is a pure READ (no transaction, no lock). Safe under SQLite WAL
        for concurrent readers — used to fail fast on a vectorizer mismatch
        BEFORE the caller pays for model loading.
        """
        if self.conn is None:
            return None
        try:
            return db.get_store_metadata(self.conn, "vectorizer_info")
        except Exception:
            return None

    def _verify_vectorizer_compatibility_body(self) -> None:
        """Verify that the configured vectorizer matches the DB's stored one.

        The READ path (existing DB already carries ``vectorizer_info``) takes
        **no file lock**: it only reads ``store_metadata`` (safe under SQLite
        WAL for concurrent readers) and performs no write. This is critical —
        a ``FileLock.acquire()`` on the verify step can block for tens of
        seconds on Windows when another thread/process briefly holds the same
        ``.lock`` path (e.g. AITIANA's StoreDetailsWorker opening the same DB),
        which manifested as a ~52 s post-panel stall on an existing database.

        Only the WRITE path (first-open / legacy DB with no stored
        ``vectorizer_info``) acquires the lock — and re-checks inside it
        (double-checked locking) so concurrent first-openers stay correct.
        """
        assert self.conn is not None
        unique_name_from_instance = self.vectorizer_manager._create_unique_name(
            self.vectorizer_name, self.vectorizer_config
        )

        stored_info_json = db.get_store_metadata(self.conn, "vectorizer_info")
        if stored_info_json:
            # Read-only compatibility check — no lock required, no write occurs.
            self._assert_vectorizer_compatibility(stored_info_json, unique_name_from_instance)
            return

        # Write path: serialize only the initial vectorizer_info write.
        with self._optional_file_lock_context("write vectorizer compatibility info"):
            stored_info_json = db.get_store_metadata(self.conn, "vectorizer_info")
            if stored_info_json:
                self._assert_vectorizer_compatibility(stored_info_json, unique_name_from_instance)
                return

            vectorizer_info = {
                "unique_name": unique_name_from_instance,
                "name": self.vectorizer_name,
                "vectorizer_name": self.vectorizer_name,
                "vectorizer_config": self.vectorizer_config,
                "dim": self.vectorizer.dim,
                "dtype": self.vectorizer.dtype.name,
            }
            try:
                self.conn.execute("BEGIN")
                db.set_store_metadata(self.conn, "vectorizer_info", json.dumps(vectorizer_info))
                self.conn.commit()
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise SafeStoreError("Failed to store vectorizer info in database") from e

    def _assert_vectorizer_compatibility(self, stored_info_json: str, unique_name_from_instance: str) -> None:
        stored_info = json.loads(stored_info_json)
        stored_unique = stored_info.get("unique_name", "")

        stored_vec_name = stored_info.get("vectorizer_name") or stored_info.get("name") or stored_unique.split(":")[0]
        stored_config = stored_info.get("vectorizer_config")
        if stored_config is None and ":" in stored_unique:
            try:
                stored_config = json.loads(stored_unique.split(":", 1)[1])
            except Exception:
                stored_config = {}

        stored_semantic_id = self.vectorizer_manager._create_unique_name(stored_vec_name, stored_config)

        stored_dim = stored_info.get("dim")
        current_dim = getattr(self.vectorizer, "dim", None)
        dim_mismatch = (stored_dim is not None and current_dim is not None and stored_dim != current_dim)

        if stored_semantic_id != unique_name_from_instance or dim_mismatch:
            raise ConfigurationError(
                f"Database at '{self.db_path}' has an incompatible vectorizer: '{stored_info.get('unique_name')}'. "
                f"This instance is configured with '{unique_name_from_instance}'."
            )

    def _ensure_chunking_tokenizer(self):
        """Resolve the chunking tokenizer lazily, on first actual chunking call.

        Deferring this away from ``__init__`` prevents the constructor from
        blocking on a tiktoken encoding download (or a slow regex build) —
        which is very noticeable on Windows and completely unnecessary when
        the store is merely being opened for inspection.

        Resolution order:
          1. Native tokenizer exposed by the vectorizer (no external download).
          2. User-supplied ``custom_tokenizer`` config.
          3. tiktoken ``cl100k_base`` fallback.

        The resolved tokenizer is cached in ``self.tokenizer_for_chunking``;
        subsequent calls return immediately. Idempotent and thread-safe under
        the instance lock (all call sites already hold it).
        """
        if self.tokenizer_for_chunking is not None:
            return self.tokenizer_for_chunking

        if self.vectorizer is not None and hasattr(self.vectorizer, "get_tokenizer"):
            native = self.vectorizer.get_tokenizer()
            if native is not None:
                self.tokenizer_for_chunking = native
                return self.tokenizer_for_chunking

        if self.custom_tokenizer is not None:
            self.tokenizer_for_chunking = get_tokenizer(self.custom_tokenizer)
        else:
            self.tokenizer_for_chunking = get_tokenizer({"name": "tiktoken", "model": "cl100k_base"})
        return self.tokenizer_for_chunking

    def _connect_and_initialize(self) -> None:
        with self._optional_file_lock_context("DB connection/schema setup"):
            if self.conn is None or self._is_closed:
                self.conn = db.connect_db(self.db_path)
                db.initialize_schema(self.conn)
                self._is_closed = False
            self._load_or_initialize_store_properties()

    def _load_or_initialize_store_properties(self) -> None:
        assert self.conn is not None
        try:
            self.conn.execute("BEGIN")
            db_name = db.get_store_metadata(self.conn, "store_name")
            if db_name is None:
                if self.name: db.set_store_metadata(self.conn, "store_name", self.name)
                if self.description: db.set_store_metadata(self.conn, "store_description", self.description)
                if self.metadata: db.set_store_metadata(self.conn, "store_metadata", json.dumps(self.metadata))
            else:
                self.name = db_name
                self.description = db.get_store_metadata(self.conn, "store_description")
                meta_json = db.get_store_metadata(self.conn, "store_metadata")
                self.metadata = json.loads(meta_json) if meta_json else None

            existing_config = db.get_store_metadata(self.conn, "store_config")
            current_config = {
                'vectorizer_name': self.vectorizer_name,
                'vectorizer_config': self.vectorizer_config,
                'chunk_size': self.chunk_size,
                'chunk_overlap': self.chunk_overlap,
                'chunking_strategy': self.chunking_strategy,
                'expand_before': self.expand_before,
                'expand_after': self.expand_after,
                'text_cleaner': self.text_cleaner_name,
                'chunking_kwargs': self.chunking_kwargs,
            }
            if existing_config is None:
                db.set_store_metadata(self.conn, "store_config", json.dumps(current_config))
            elif getattr(self, "_explicit_config_overrides", None):
                # Caller opened an existing store with explicit kwargs (e.g. a new
                # chunk_size): refresh the persisted store_config so inspection
                # reflects the effective configuration instead of stale values.
                try:
                    stored = json.loads(existing_config) if existing_config else {}
                except (json.JSONDecodeError, TypeError):
                    stored = {}
                stored.update(current_config)
                db.set_store_metadata(self.conn, "store_config", json.dumps(stored))

            self.conn.commit()
        except Exception as e:
            if self.conn.in_transaction: self.conn.rollback()
            raise SafeStoreError("Failed to load/initialize store properties") from e
    
    @contextmanager
    def _optional_file_lock_context(self, description: Optional[str] = None) -> ContextManager[None]:
        if self._file_lock:
            try:
                op_name = description.split(':')[0]
                ASCIIColors.info(f"[SafeStore timing] lock ATTEMPT for '{op_name}'")
                t_acquire = time.monotonic()
                with self._file_lock:
                    acquire_ms = (time.monotonic() - t_acquire) * 1000.0
                    ASCIIColors.info(f"Write lock acquired for {op_name} (waited {acquire_ms:.1f} ms)")
                    t_body = time.monotonic()
                    yield
                    body_ms = (time.monotonic() - t_body) * 1000.0
                    ASCIIColors.info(f"[SafeStore timing] locked body '{op_name}' took {body_ms:.1f} ms")
                ASCIIColors.debug(f"Write lock released for {description}")
            except Timeout as e:
                msg = f"Timeout ({self.lock_timeout}s) acquiring write lock for {description}"
                ASCIIColors.error(msg)
                raise ConcurrencyError(msg) from e
        else:
            yield
    
    def close(self) -> None:
        with self._instance_lock:
            if self.conn:
                try:
                    self.conn.close()
                except Exception:
                    pass
                self.conn = None
            self._is_closed = True

            if self._graph_store is not None:
                self._graph_store = None

            # Cleanly unload vectorizer and release VRAM/RAM
            if hasattr(self, 'vectorizer') and self.vectorizer is not None:
                try:
                    self.vectorizer.close()
                except Exception:
                    pass
                self.vectorizer = None

            self.tokenizer_for_chunking = None

            if hasattr(self, 'vectorizer_manager') and self.vectorizer_manager is not None:
                self.vectorizer_manager.clear_cache()

            if self._is_temp_file_db and self._temp_db_actual_path:
                self._manual_cleanup_temp_files_on_error()

            # Global garbage collection and PyTorch CUDA/MPS cache purge
            SafeStore.clear_gpu_memory()
            ASCIIColors.info("safe_store connection closed.")

    def unload_vectorizer(self) -> None:
        """
        Forces immediate unloading of the vectorizer model and purges GPU VRAM
        while keeping the SafeStore connection open.
        """
        with self._instance_lock:
            if hasattr(self, 'vectorizer') and self.vectorizer is not None:
                try:
                    self.vectorizer.close()
                except Exception:
                    pass
                self.vectorizer = None
            self.tokenizer_for_chunking = None
            if hasattr(self, 'vectorizer_manager') and self.vectorizer_manager is not None:
                self.vectorizer_manager.clear_cache()
            SafeStore.clear_gpu_memory()

    @staticmethod
    def clear_gpu_memory() -> None:
        """Forces Python garbage collection and clears PyTorch CUDA and MPS VRAM caches."""
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            if not getattr(self, '_is_closed', True):
                self.close()
        except Exception:
            pass

    def _manual_cleanup_temp_files_on_error(self):
        if self._temp_db_actual_path:
            Path(self._temp_db_actual_path).unlink(missing_ok=True)
            if self.lock_path:
                Path(self.lock_path).unlink(missing_ok=True)
            self._temp_db_actual_path = None

    def __enter__(self):
        with self._instance_lock:
            if self._is_closed or self.conn is None:
                self._connect_and_initialize()
                self._initialize_and_verify_vectorizer()
            return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        ASCIIColors.debug("safe_store context closed cleanly.")
        self.close()

    def _ensure_connection(self) -> None:
        if self._is_closed or self.conn is None:
            self._connect_and_initialize()
            self._initialize_and_verify_vectorizer()

    @property
    def page_index(self) -> PageIndex:
        if self._page_index is None:
            self._page_index = PageIndex(self)
        return self._page_index

    @property
    def datalake(self) -> DatalakeViewer:
        if self._datalake_viewer is None:
            self._datalake_viewer = DatalakeViewer(self)
        return self._datalake_viewer

    @property
    def clusterer(self) -> DocumentClusterer:
        if self._clusterer is None:
            self._clusterer = DocumentClusterer(self)
        return self._clusterer

    def cluster_documents(
        self,
        n_clusters: Union[int, Literal['auto']] = 'auto',
        method: Literal['kmeans', 'agglomerative'] = 'kmeans',
        generate_themes: bool = True,
        save_to_store: bool = True,
        filter_doc_ids: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """
        Clusters all stored documents using semantic vector centroids and synthesizes
        thematic metadata (titles, descriptions, topic tags) for each group.
        """
        with self._instance_lock:
            self._ensure_connection()
            return self.clusterer.cluster_documents(
                n_clusters=n_clusters,
                method=method,
                generate_themes=generate_themes,
                save_to_store=save_to_store,
                filter_doc_ids=filter_doc_ids
            )

    def get_document_clusters(self, use_cache: bool = True, allow_outdated: bool = False) -> List[Dict[str, Any]]:
        """
        Returns document clusters and thematic groups. Loads from persistent cache if available.
        """
        with self._instance_lock:
            self._ensure_connection()
            if use_cache:
                # Read-through stale semantics: an outdated flag means "serve the
                # full unaltered cached snapshot", never a partial recompute.
                cached = self.clusterer.get_cached_clusters(allow_outdated=True)
                if cached is not None:
                    return cached
            return self.cluster_documents()

    def get_database_info(self, print_summary: bool = False) -> Dict[str, Any]:
        """
        Gathers comprehensive diagnostics and metadata about the database:
        - Vectorizer info (name, config, dimension, dtype)
        - Chunking and cleaning configuration
        - Documents summary with individual chunk counts and metadata
        - Ontology schema presence & summary
        - Knowledge Graph metrics (total nodes, relationships, label counts)
        """
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            cursor = self.conn.cursor()

            # 1. Document metrics & chunk counts per document
            cursor.execute("""
                SELECT d.doc_id, d.file_path, d.file_hash, d.added_timestamp, d.is_encrypted,
                       COUNT(c.chunk_id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON d.doc_id = c.doc_id
                GROUP BY d.doc_id
                ORDER BY d.doc_id ASC
            """)
            raw_docs = cursor.fetchall()

            docs_info = []
            total_chunks = 0
            for r in raw_docs:
                doc_id, f_path, f_hash, ts, is_enc, c_count = r
                total_chunks += (c_count or 0)

                # Fetch metadata for this doc
                doc_row = db.get_document_record_by_id(self.conn, doc_id)
                meta_dict = None
                if doc_row and doc_row[4]:
                    meta_b = doc_row[4]
                    if is_enc and self.encryptor.is_enabled:
                        try: meta_dict = json.loads(self.encryptor.decrypt(meta_b))
                        except Exception: meta_dict = {"encrypted": True}
                    elif not is_enc:
                        try: meta_dict = json.loads(meta_b.decode('utf-8'))
                        except Exception: meta_dict = {}

                docs_info.append({
                    "doc_id": doc_id,
                    "file_path": f_path,
                    "document_title": Path(f_path).name,
                    "chunk_count": c_count or 0,
                    "file_hash": f_hash,
                    "added_timestamp": ts,
                    "is_encrypted": bool(is_enc),
                    "metadata": meta_dict
                })

            # 2. Vectorizer Details
            v_details = self.get_vectorization_details() or {
                "name": self.vectorizer_name,
                "config": self.vectorizer_config,
                "dim": getattr(self.vectorizer, 'dim', None),
                "dtype": str(getattr(self.vectorizer, 'dtype', 'float32'))
            }

            # 3. Knowledge Graph Metrics
            graph_info = None
            try:
                cursor.execute("SELECT COUNT(*) FROM graph_nodes")
                total_nodes = cursor.fetchone()[0] or 0

                cursor.execute("SELECT COUNT(*) FROM graph_relationships")
                total_rels = cursor.fetchone()[0] or 0

                cursor.execute("SELECT node_label, COUNT(*) FROM graph_nodes GROUP BY node_label")
                node_breakdown = {row[0]: row[1] for row in cursor.fetchall()}

                cursor.execute("SELECT relationship_type, COUNT(*) FROM graph_relationships GROUP BY relationship_type")
                rel_breakdown = {row[0]: row[1] for row in cursor.fetchall()}

                cursor.execute("SELECT COUNT(*) FROM node_chunk_links")
                total_links = cursor.fetchone()[0] or 0

                graph_info = {
                    "total_nodes": total_nodes,
                    "total_relationships": total_rels,
                    "total_provenance_links": total_links,
                    "nodes_by_label": node_breakdown,
                    "relationships_by_type": rel_breakdown
                }
            except Exception:
                graph_info = {"total_nodes": 0, "total_relationships": 0, "nodes_by_label": {}, "relationships_by_type": {}}

            # 4. Ontology Inspection
            ontology_info = None
            if self.metadata and isinstance(self.metadata, dict) and "ontology" in self.metadata:
                ont = self.metadata["ontology"]
                if isinstance(ont, dict):
                    ontology_info = {
                        "defined_classes": list(ont.get("nodes", {}).keys()),
                        "defined_relationships": list(ont.get("relationships", {}).keys())
                    }
                else:
                    ontology_info = {"raw": str(ont)[:300]}

            info_payload = {
                "database_path": self.db_path,
                "store_name": self.name,
                "store_description": self.description,
                "is_in_memory": self._is_in_memory,
                "encryption_enabled": self.encryptor.is_enabled,
                "vectorizer": v_details,
                "chunking_configuration": {
                    "strategy": self.chunking_strategy,
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                    "expand_before": self.expand_before,
                    "expand_after": self.expand_after,
                    "text_cleaner": self.text_cleaner_name
                },
                "documents": {
                    "total_documents": len(docs_info),
                    "total_chunks": total_chunks,
                    "list": docs_info
                },
                "knowledge_graph": graph_info,
                "ontology": ontology_info
            }

            if print_summary:
                self._print_database_info_summary(info_payload)

            return info_payload

    def info(self, print_summary: bool = True) -> Dict[str, Any]:
        """Convenience alias for get_database_info(). Default prints formatted summary."""
        return self.get_database_info(print_summary=print_summary)

    def get_infos(self, print_summary: bool = False) -> Dict[str, Any]:
        """Convenience alias for get_database_info()."""
        return self.get_database_info(print_summary=print_summary)

    def _print_database_info_summary(self, info: Dict[str, Any]) -> None:
        """Prints a human-readable, diagnostic ASCII summary of the database state."""
        ASCIIColors.panel(f"""[bold cyan]SafeStore Database Information[/bold cyan]
Database Path : {info['database_path']}
Store Name    : {info['store_name']} ({info['store_description'] or 'No description'})
Encrypted     : {'[green]YES (Fernet)[/green]' if info['encryption_enabled'] else '[yellow]NO[/yellow]'}

[bold yellow]── Vectorizer ──[/bold yellow]
Name          : {info['vectorizer'].get('name', 'st')}
Dimension     : {info['vectorizer'].get('dim', 'N/A')}
Dtype         : {info['vectorizer'].get('dtype', 'N/A')}

[bold yellow]── Chunking & Processing ──[/bold yellow]
Strategy      : {info['chunking_configuration']['strategy']}
Chunk Size    : {info['chunking_configuration']['chunk_size']} tokens (chars for 'character' strategy) (Overlap: {info['chunking_configuration']['chunk_overlap']})
Text Cleaner  : {info['chunking_configuration']['text_cleaner']}

[bold yellow]── Documents ({info['documents']['total_documents']} docs, {info['documents']['total_chunks']} chunks) ──[/bold yellow]""" + "".join(
    f"\n  • [ID {d['doc_id']}] {d['document_title']}: {d['chunk_count']} chunks ({'Encrypted' if d['is_encrypted'] else 'Plaintext'})"
    for d in info['documents']['list']
) + f"""

[bold yellow]── Knowledge Graph ──[/bold yellow]
Total Nodes   : {info['knowledge_graph']['total_nodes']} ({info['knowledge_graph']['nodes_by_label']})
Total Edges   : {info['knowledge_graph']['total_relationships']} ({info['knowledge_graph']['relationships_by_type']})
Chunk Links   : {info['knowledge_graph']['total_provenance_links']}

[bold yellow]── Ontology ──[/bold yellow]
{info['ontology'] if info['ontology'] else 'None configured'}
""", "[bold][magenta]DATABASE DIAGNOSTICS[/bold][/magenta]")

    def get_properties(self) -> Dict[str, Any]:
        """Returns the high-level configuration and metadata of the store."""
        with self._instance_lock:
            self._ensure_connection()
            return {
                "name": self.name,
                "description": self.description,
                "metadata": self.metadata,
                "vectorizer_name": self.vectorizer_name,
                "vectorizer_config": self.vectorizer_config,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "chunking_strategy": self.chunking_strategy
            }

    def update_properties(
        self,
        properties: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        overwrite_metadata: bool = False
    ) -> None:
        """Updates store description or metadata properties with persistence."""
        with self._instance_lock, self._optional_file_lock_context("update_properties"):
            self._ensure_connection()
            assert self.conn is not None
            try:
                self.conn.execute("BEGIN")
                if properties:
                    if "name" in properties:
                        self.name = properties["name"]
                        db.set_store_metadata(self.conn, "store_name", self.name or "")
                    if "description" in properties:
                        self.description = properties["description"]
                        db.set_store_metadata(self.conn, "store_description", self.description or "")
                    if "metadata" in properties:
                        metadata = properties["metadata"]
                if metadata is not None:
                    if overwrite_metadata or self.metadata is None:
                        self.metadata = metadata
                    else:
                        self.metadata.update(metadata)
                    db.set_store_metadata(self.conn, "store_metadata", json.dumps(self.metadata))
                self.conn.commit()
            except Exception as e:
                if self.conn.in_transaction:
                    self.conn.rollback()
                raise SafeStoreError(f"Failed to update store properties: {e}") from e

    def clear_datalake_cache(self) -> int:
        """Marks cached 2D/3D projections and clusters as outdated."""
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None
            return db.clear_projection_cache(self.conn)

    def is_datalake_outdated(self) -> bool:
        """Returns True if new documents have been added since the datalake projection was computed."""
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None
            return db.get_store_metadata(self.conn, "datalake_outdated") == "true"

    def is_clusters_outdated(self) -> bool:
        """Returns True if new documents have been added since document clusters were generated."""
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None
            return db.get_store_metadata(self.conn, "clusters_outdated") == "true"

    def mark_datalake_clean(self) -> None:
        """Marks datalake projection cache as up to date."""
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None
            db.set_store_metadata(self.conn, "datalake_outdated", "false")

    def mark_clusters_clean(self) -> None:
        """Marks document clusters cache as up to date."""
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None
            db.set_store_metadata(self.conn, "clusters_outdated", "false")

    def export_db_file(self, destination_path: Union[str, Path]) -> Path:
        """
        Atomically exports the database to a destination .db file using SQLite's online backup API.
        Safely checkpoints WAL logs into a clean, standalone SQLite database file.
        """
        with self._instance_lock, self._optional_file_lock_context("export_db_file"):
            self._ensure_connection()
            assert self.conn is not None
            dest_path = Path(destination_path).resolve()
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if dest_path.exists():
                dest_path.unlink()
            dest_conn = sqlite3.connect(str(dest_path))
            try:
                self.conn.backup(dest_conn)
            finally:
                dest_conn.close()
            ASCIIColors.success(f"Database exported successfully to '{dest_path}'.")
            return dest_path

    @classmethod
    def import_db_file(
        cls,
        source_path: Union[str, Path],
        destination_db_path: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> "SafeStore":
        """
        Imports an external SQLite .db file into SafeStore using SQLite's online backup API.
        """
        src_file = Path(source_path).resolve()
        if not src_file.exists():
            raise FileHandlingError(f"Source database file not found: '{src_file}'")

        if destination_db_path is None:
            destination_db_path = src_file.name

        dest_file = Path(destination_db_path).resolve()
        dest_file.parent.mkdir(parents=True, exist_ok=True)

        src_conn = sqlite3.connect(f"file:{src_file}?mode=ro", uri=True)
        dest_conn = sqlite3.connect(str(dest_file))
        try:
            src_conn.backup(dest_conn)
        finally:
            src_conn.close()
            dest_conn.close()

        return cls(db_path=dest_file, **kwargs)

    def _get_file_hash(self, file_path: Path) -> str:
        hasher = self._file_hasher()
        with open(file_path, 'rb') as f:
            while chunk := f.read(8192): hasher.update(chunk)
        return hasher.hexdigest()

    def _get_text_hash(self, text: str) -> str:
        hasher = self._file_hasher()
        hasher.update(text.encode("utf-8"))
        return hasher.hexdigest()

    @property
    def DEFAULT_VECTORIZER(self):
        return self.vectorizer_name

    def add_document(
        self,
        file_path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        force_reindex: bool = False,
        vectorize_with_metadata: bool = True,
        chunk_processor: Optional[Callable[[str, Dict[str, Any]], str]] = None,
        skip_chunking: bool = False,
        remove_line_returns: Optional[bool] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        chunking_strategy: Optional[str] = None,
        metadata_mode: Optional[Union[str, DocMetadataMode]] = None
    ) -> Dict[str, int]:
        with self._instance_lock:
            self._ensure_connection()
            return self._add_content_impl(
                content_id=str(Path(file_path).resolve()),
                content_loader=lambda: parser.parse_document(file_path),
                hash_loader=lambda: self._get_file_hash(Path(file_path)),
                metadata=metadata,
                tags=tags,
                force_reindex=force_reindex,
                vectorize_with_metadata=vectorize_with_metadata,
                chunk_processor=chunk_processor,
                skip_chunking=skip_chunking,
                op_chunk_size=chunk_size,
                op_chunk_overlap=chunk_overlap,
                op_chunking_strategy=chunking_strategy,
                metadata_mode=metadata_mode
            )

    def add_text(
        self,
        unique_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        force_reindex: bool = False,
        vectorize_with_metadata: bool = True,
        chunk_processor: Optional[Callable[[str, Dict[str, Any]], str]] = None,
        skip_chunking: bool = False,
        remove_line_returns: Optional[bool] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        chunking_strategy: Optional[str] = None,
        metadata_mode: Optional[Union[str, DocMetadataMode]] = None
    ) -> Dict[str, int]:
        with self._instance_lock:
            self._ensure_connection()
            return self._add_content_impl(
                content_id=unique_id,
                content_loader=lambda: text,
                hash_loader=lambda: self._get_text_hash(text),
                metadata=metadata,
                tags=tags,
                force_reindex=force_reindex,
                vectorize_with_metadata=vectorize_with_metadata,
                chunk_processor=chunk_processor,
                skip_chunking=skip_chunking,
                op_chunk_size=chunk_size,
                op_chunk_overlap=chunk_overlap,
                op_chunking_strategy=chunking_strategy,
                metadata_mode=metadata_mode
            )

    def _add_content_impl(self, content_id, content_loader, hash_loader, metadata, tags, force_reindex, vectorize_with_metadata, chunk_processor, skip_chunking, remove_line_returns=None, op_chunk_size=None, op_chunk_overlap=None, op_chunking_strategy=None, metadata_mode=None) -> Dict[str, int]:
        self._ensure_connection()
        assert self.conn and self.vectorizer is not None
        filename_for_log = Path(content_id).name

        with self._optional_file_lock_context(f"add_document: {filename_for_log}"):
            try:
                current_hash = hash_loader()
            except (OSError, FileNotFoundError) as e:
                msg = f"File not found when trying to hash: {content_id}"
                ASCIIColors.error(f"Error during add_document: FileHandlingError: {msg}")
                raise FileHandlingError(msg) from e
            except FileHandlingError as e:
                ASCIIColors.error(f"Error during add_document: FileHandlingError: {e}")
                raise

            res = self.conn.execute("SELECT doc_id, file_hash FROM documents WHERE file_path = ?", (content_id,)).fetchone()
            existing_doc_id, existing_hash = res if res else (None, None)

            if not force_reindex and existing_hash == current_hash and existing_doc_id:
                if self.conn.execute("SELECT 1 FROM vectors v JOIN chunks c ON v.chunk_id = c.chunk_id WHERE c.doc_id = ? LIMIT 1", (existing_doc_id,)).fetchone():
                    ASCIIColors.info(f"Document '{filename_for_log}' is unchanged.")
                    ASCIIColors.success(f"Vectorization '{self.vectorizer_name}' already exists for unchanged '{filename_for_log}'. Skipping.")
                    return {"num_chunks_added": 0, "num_chunks_ignored": 0}
            
            if existing_doc_id and existing_hash != current_hash:
                ASCIIColors.warning(f"Document '{filename_for_log}' has changed (hash mismatch). Re-indexing...")
            elif existing_doc_id and force_reindex:
                ASCIIColors.info(f"Force re-indexing requested for '{filename_for_log}'.")
            else:
                ASCIIColors.info(f"Document '{filename_for_log}' is new.")

            ASCIIColors.info(f"Starting indexing process for: {filename_for_log}")
            
            try:
                full_text = content_loader()
            except ConfigurationError as e:
                ASCIIColors.warning(str(e))
                ASCIIColors.error(f"Error during add_document: ConfigurationError: {e}")
                raise e
            except ParsingError as e:
                if "encrypted" in str(e).lower():
                    ASCIIColors.warning(f"File '{content_id}' content is encrypted. Skipping.")
                    return {"num_chunks_added": 0, "num_chunks_ignored": 0}
                ASCIIColors.warning(f"File '{content_id}' is empty or not readable. Error: {e}")
                return {"num_chunks_added": 0, "num_chunks_ignored": 0}
            except (FileHandlingError, OSError) as e:
                ASCIIColors.error(f"Error during add_document: FileHandlingError: {e}")
                raise e
            except Exception as e:
                 ASCIIColors.error(f"Error during add_document: {type(e).__name__}: {e}")
                 raise e

            if not full_text or not full_text.strip():
                 ASCIIColors.warning(f"No chunks generated for {filename_for_log}. Document record saved, but skipping vectorization.")
                 try:
                    self.conn.execute("BEGIN")
                    db.add_document_record(self.conn, file_path=content_id, file_hash=current_hash, full_text=full_text, is_encrypted=self.encryptor.is_enabled)
                    self.conn.commit()
                 except Exception:
                    if self.conn.in_transaction: self.conn.rollback()
                 return {"num_chunks_added": 0, "num_chunks_ignored": 0}

            should_remove_lr = self.remove_line_returns if remove_line_returns is None else remove_line_returns
            cleaner = get_cleaner(self.text_cleaner_name, remove_line_returns=should_remove_lr) if should_remove_lr != self.remove_line_returns else self.text_cleaner
            cleaned_text = cleaner(full_text)
            
            c_size = op_chunk_size if op_chunk_size is not None else self.chunk_size
            c_overlap = op_chunk_overlap if op_chunk_overlap is not None else self.chunk_overlap
            c_strategy = op_chunking_strategy if op_chunking_strategy is not None else self.chunking_strategy

            # Resolve the chunking tokenizer lazily — never during store init. This
            # absorbs the one-time tiktoken / custom-tokenizer cost at first ingest,
            # where it is expected, instead of on every SafeStore() open.
            if c_strategy in ('token', 'paragraph', 'semantic', 'recursive'):
                chunk_tokenizer = self._ensure_chunking_tokenizer()
            else:
                chunk_tokenizer = None

            raw_chunks_data = []
            if skip_chunking:
                storage_text = cleaned_text
                v_text = chunk_tokenizer.decode(chunk_tokenizer.encode(cleaned_text)[:c_size]) if chunk_tokenizer else cleaned_text[:c_size]
                raw_chunks_data = [(v_text, storage_text)]
            else:
                raw_chunks_data = chunking.generate_chunks(
                    text=cleaned_text, 
                    strategy=c_strategy, 
                    chunk_size=c_size,
                    chunk_overlap=c_overlap, 
                    expand_before=self.expand_before,
                    expand_after=self.expand_after, 
                    tokenizer=chunk_tokenizer,
                    vectorizer_fn=self.vectorizer.vectorize if c_strategy == 'semantic' else None,
                    **self.chunking_kwargs
                )

            processed_chunks_data = [(chunk_processor(v, metadata or {}) if chunk_processor else v, chunk_processor(s, metadata or {}) if chunk_processor else s) for v, s in raw_chunks_data]
            valid_chunks_data = [chunk for chunk in processed_chunks_data if chunk[0] and chunk[0].strip()]
            num_ignored = len(processed_chunks_data) - len(valid_chunks_data)

            if not valid_chunks_data:
                ASCIIColors.warning(f"No chunks generated for {filename_for_log}. Document record saved, but skipping vectorization.")
                return {"num_chunks_added": 0, "num_chunks_ignored": num_ignored}

            ASCIIColors.info(f"Generated {len(valid_chunks_data)} chunks for {filename_for_log}")
            ASCIIColors.info(f"Vectorizing {len(valid_chunks_data)} chunks using '{self.vectorizer_name}'")

            vector_texts = [item[0] for item in valid_chunks_data]
            storage_texts = [item[1] for item in valid_chunks_data]
            
            if vectorize_with_metadata and metadata:
                metadata_string = "--- Document Context ---\n" + "\n".join(f"{str(k).title()}: {str(v)}" for k, v in metadata.items()) + "\n------------------------\n\n"
                vector_texts = [metadata_string + text for text in vector_texts]
            elif vectorize_with_metadata:
                # No document metadata supplied: warn once so operators know that
                # query results will carry only the filename header (not doc-level
                # metadata). Use `metadata_mode="parsed"` or an explicit `metadata=`
                # dict to enrich chunks.
                ASCIIColors.warning(
                    f"Document '{filename_for_log}' is being indexed without `metadata=`. "
                    f"Query results will only expose its filename header. "
                    f"Pass `metadata={{...}}` or `metadata_mode='parsed'` to add context."
                )

            if hasattr(self.vectorizer, 'fit') and hasattr(self.vectorizer, '_fitted') and not self.vectorizer._fitted:
                if self.vectorizer_name in ['tf_idf', 'tfidf']:
                    ASCIIColors.warning(f"TF-IDF vectorizer '{self.vectorizer_name}' is not fitted. Fitting ONLY on chunks from '{filename_for_log}'")
                self.vectorizer.fit(vector_texts)

            vectors = self.vectorizer.vectorize(vector_texts)

            try:
                if not self.conn.in_transaction:
                    self.conn.execute("BEGIN")
                doc_id = db.get_document_id_by_path(self.conn, content_id)
                if doc_id:
                    self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                    ASCIIColors.debug("Deleted old chunks/vectors")

                meta_blob = self.encryptor.encrypt(json.dumps(metadata)) if metadata and self.encryptor.is_enabled else (json.dumps(metadata).encode('utf-8') if metadata else None)

                enc_path_blob = self.encryptor.encrypt(content_id) if self.encryptor.is_enabled else None
                stored_full_text = self.encryptor.encrypt_str(full_text) if self.encryptor.is_enabled and full_text else full_text
                if doc_id:
                    stored_p = f"enc:{self.encryptor.blind_hash(content_id)}" if self.encryptor.is_enabled else content_id
                    self.conn.execute("UPDATE documents SET file_path=?, file_hash=?, full_text=?, metadata=?, is_encrypted=?, encrypted_path=? WHERE doc_id=?",
                                     (stored_p, current_hash, stored_full_text, meta_blob, 1 if self.encryptor.is_enabled else 0, enc_path_blob, doc_id))
                else:
                    doc_id = db.add_document_record(self.conn, content_id, current_hash, stored_full_text, meta_blob, self.encryptor.is_enabled, enc_path_blob, self.encryptor)

                tags_str = ",".join(sorted(list(set(tags)))) if tags else None

                # PARSED metadata mode: structurally locate each chunk and attach
                # breadcrumb path + doc-level metadata (zero LLM calls).
                parsed_parser = None
                if metadata_mode is not None and DocMetadataMode.resolve(metadata_mode) is DocMetadataMode.PARSED:
                    try:
                        parsed_parser = chunking.build_metadata_parser(cleaned_text, content_id)
                    except Exception as e:
                        ASCIIColors.warning(f"Parsed metadata extraction failed for '{filename_for_log}': {e}")
                        parsed_parser = None

                find_cursor = 0
                for i, storage_text in enumerate(storage_texts):
                    chunk_tags = tags_str
                    if parsed_parser is not None and not self.encryptor.is_enabled:
                        start = cleaned_text.find(storage_text, find_cursor)
                        if start == -1:  # fallback: allow out-of-order/duplicate matches
                            start = cleaned_text.find(storage_text)
                        if start != -1:
                            find_cursor = start + len(storage_text)
                            chunk_meta = parsed_parser.enrich(start, start + len(storage_text))
                            envelope: Dict[str, Any] = {"_metadata": chunk_meta}
                            if tags:
                                envelope["_tags"] = sorted(list(set(tags)))
                            chunk_tags = json.dumps(envelope)

                    t_store = self.encryptor.encrypt(storage_text) if self.encryptor.is_enabled else storage_text
                    cid = db.add_chunk_record(self.conn, doc_id, t_store, 0, 0, i, tags=chunk_tags, is_encrypted=self.encryptor.is_enabled)
                    db.add_vector_record(self.conn, cid, np.ascontiguousarray(vectors[i], dtype=self.vectorizer.dtype))

                self.clear_datalake_cache()
                self.conn.commit()

                if doc_id and hasattr(self.vectorizer, 'on_document_indexed') and callable(getattr(self.vectorizer, 'on_document_indexed')):
                    try:
                        self.vectorizer.on_document_indexed(self.conn, doc_id, storage_texts)
                    except Exception as hook_err:
                        ASCIIColors.warning(f"Vectorizer hook 'on_document_indexed' failed: {hook_err}")

                ASCIIColors.success(f"Successfully processed '{filename_for_log}' with vectorizer '{self.vectorizer_name}'")
                return {"num_chunks_added": len(valid_chunks_data), "num_chunks_ignored": num_ignored}

            except Exception as e:
                if self.conn and self.conn.in_transaction: self.conn.rollback()
                raise SafeStoreError(f"Database transaction failed for '{content_id}': {e}") from e

    def reconstruct_overlapping_chunks(
        self,
        results: List[Dict[str, Any]],
        add_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Reconstructs overlapping and fragmented query results into coherent, chronologically
        ordered document texts with overlap deduplication, non-contiguous gap indicators ('...'),
        and unified single metadata headers per document.
        """
        with self._instance_lock:
            self._ensure_connection()
            return reconstruct_overlapping_chunks(results, store=self, add_metadata=add_metadata)

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        min_relevance_percent: float = 0.0,
        min_similarity_percent: Optional[float] = None,
        reconstruct_overlapping_chunks: bool = True,
        add_metadata: bool = True,
        group_by_document: bool = False,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Queries the vector store using dense vector similarity.
        Every result contains a standardized 0-100 grade (relevance_score & similarity_percent).
        Results below min_relevance_percent are excluded.
        If reconstruct_overlapping_chunks is True, overlapping chunks are fused in chronological order.
        If group_by_document is True, chunks are aggregated into one entry per document
        (see `group_results_by_document`); each document's `relevance_score` equals the
        maximum chunk relevance for backward compatibility.
        """
        should_reconstruct = reconstruct_overlapping_chunks or kwargs.get('reconstruct_chunks', False)
        should_group = group_by_document or kwargs.get('group_by_document', False)
        threshold = min_similarity_percent if min_similarity_percent is not None else min_relevance_percent

        # When grouping, `top_k` is a document budget, not a chunk budget.
        # Over-fetch chunks so multiple distinct documents survive the top-K cuts.
        chunk_fetch_k = self._resolve_chunk_fetch_k(top_k) if should_group else top_k

        with self._instance_lock:
            ASCIIColors.info(f"Received query. Searching with '{self.vectorizer_name}', top_k={top_k}, threshold={threshold}%")

            self._ensure_connection()
            assert self.conn and self.vectorizer is not None
            custom_search = getattr(self.vectorizer, 'custom_search', None)
            if callable(custom_search):
                raw_hits = custom_search(self.conn, query_text, chunk_fetch_k, threshold)
                if should_group:
                    return self.group_results_by_document(raw_hits, top_k_docs=top_k if top_k > 0 else None)
                return raw_hits

            query_vector = self.vectorizer.vectorize([query_text])[0]

            with self._optional_file_lock_context("query - fetch vectors"):
                self._ensure_connection()
                assert self.conn is not None
                all_vectors_data = self.conn.execute("SELECT v.chunk_id, v.vector_data FROM vectors v").fetchall()

            if not all_vectors_data: 
                return []

            chunk_ids, vector_blobs = zip(*all_vectors_data)
            candidate_vectors = np.array([db.reconstruct_vector(blob, self.vectorizer.dtype.name) for blob in vector_blobs])

            scores = similarity.cosine_similarity(query_vector, candidate_vectors)

            # Map cosine similarity [-1.0, 1.0] to [0.0, 100.0]% grade
            percent_grades = np.clip(((scores + 1.0) / 2.0) * 100.0, 0.0, 100.0)
            pass_mask = percent_grades >= threshold

            if not np.any(pass_mask): 
                return []

            scores_passing = scores[pass_mask]
            grades_passing = percent_grades[pass_mask]
            chunk_ids_passing = np.array(chunk_ids)[pass_mask]

            k = min(chunk_fetch_k, len(scores_passing)) if chunk_fetch_k > 0 else len(scores_passing)
            top_indices = np.argsort(grades_passing)[::-1][:k]
            top_chunk_ids = chunk_ids_passing[top_indices]
            top_scores = scores_passing[top_indices]
            top_grades = grades_passing[top_indices]

            with self._optional_file_lock_context("query - fetch details"):
                self._ensure_connection()
                assert self.conn is not None
                placeholders = ','.join('?' * len(top_chunk_ids))
                sql = f"""
                    SELECT c.chunk_id, c.chunk_text, c.start_pos, c.end_pos,
                           c.is_encrypted AS chunk_is_encrypted, d.file_path,
                           d.metadata AS doc_metadata, d.is_encrypted AS doc_is_encrypted,
                           c.doc_id, c.chunk_seq, c.tags AS chunk_tags
                    FROM chunks c JOIN documents d ON c.doc_id = d.doc_id
                    WHERE c.chunk_id IN ({placeholders})
                """
                
                details_map = {}
                original_factory = self.conn.text_factory
                self.conn.text_factory = bytes
                details_raw = self.conn.execute(sql, tuple(top_chunk_ids.tolist())).fetchall()
                self.conn.text_factory = original_factory

            for row in details_raw:
                chunk_id, chunk_text_data, start, end, chunk_is_enc, path, doc_meta_data, doc_is_enc, doc_id, chunk_seq, chunk_tags_data = row

                chunk_tags_str: Optional[str] = chunk_tags_data.decode('utf-8') if chunk_tags_data else None
                
                chunk_text: str
                if chunk_is_enc:
                    chunk_text = "[Encrypted Chunk - Decryption Failed]"
                    if self.encryptor.is_enabled:
                        try: chunk_text = self.encryptor.decrypt(chunk_text_data)
                        except EncryptionError: pass
                    else: chunk_text = "[Encrypted Chunk - Key Unavailable]"
                else:
                    chunk_text = chunk_text_data.decode('utf-8')
                
                doc_metadata_text, meta_dict = "", None
                if doc_meta_data:
                    meta_json_str: Optional[str] = None
                    if doc_is_enc:
                        meta_dict = {"error": "Encrypted metadata but key is unavailable"}
                        if self.encryptor.is_enabled:
                            try: meta_json_str = self.encryptor.decrypt(doc_meta_data)
                            except EncryptionError: meta_dict = {"error": "Failed to decrypt document metadata"}
                    else:
                        meta_json_str = doc_meta_data.decode('utf-8')
                    
                    if meta_json_str:
                        try: meta_dict = json.loads(meta_json_str)
                        except json.JSONDecodeError: meta_dict = {"error": "Could not parse metadata JSON"}
                
                # Always emit a minimal document header so callers (and RAG prompts)
                # never receive a chunk stripped of its provenance. When doc-level
                # metadata is absent (e.g. ingested without `metadata=`), fall back
                # to the filename so the chunk still identifies its source.
                file_path_str = path.decode('utf-8')
                if isinstance(meta_dict, dict) and "error" not in meta_dict and meta_dict:
                    doc_metadata_text += f"--- Document: {Path(file_path_str).name} ---\n"
                    doc_metadata_text += f"Path: {file_path_str}\n"
                    for kd, vd in meta_dict.items(): doc_metadata_text += f"{str(kd).title()}: {str(vd)}\n"
                    doc_metadata_text += "------------------------\n\n"
                elif file_path_str:
                    doc_metadata_text += f"--- Document: {Path(file_path_str).name} ---\n"
                    doc_metadata_text += f"Path: {file_path_str}\n"
                    doc_metadata_text += "------------------------\n\n"

                details_map[chunk_id] = {
                    "chunk_id": int(chunk_id),
                    "doc_id": int(doc_id),
                    "chunk_seq": int(chunk_seq),
                    "raw_chunk_text": chunk_text,
                    "chunk_text": doc_metadata_text + chunk_text, "start_pos": start, "end_pos": end,
                    "file_path": file_path_str, "document_metadata": meta_dict,
                    "chunk_tags": chunk_tags_str
                }
            
            ordered_results = []
            for cid, s, g in zip(top_chunk_ids, top_scores, top_grades):
                cid_int = int(cid)
                detail = details_map.get(cid_int)
                if not detail:
                    continue
                res = dict(detail)
                grade_val = float(round(g, 2))
                res.update({
                    "chunk_id": cid_int,
                    "similarity_score": float(s),
                    "similarity_percent": grade_val,
                    "relevance_score": grade_val
                })
                ordered_results.append(res)

            if should_group:
                return self.group_results_by_document(ordered_results, top_k_docs=top_k if top_k > 0 else None)
            if should_reconstruct:
                return self.reconstruct_overlapping_chunks(ordered_results, add_metadata=add_metadata)
            return ordered_results

    def hybrid_query(
        self,
        query_text: str,
        top_k: int = 5,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
        min_relevance_percent: float = 0.0,
        min_similarity_percent: Optional[float] = None,
        reconstruct_overlapping_chunks: bool = False,
        add_metadata: bool = True,
        group_by_document: bool = False,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Executes a Tri-Modal Hybrid query combining Dense Vector search and Sparse BM25 lexical search via RRF.
        Standardizes relevance onto a 0-100 grade and filters out results below the threshold.
        If group_by_document is True, chunks are aggregated into one entry per document.
        """
        threshold = min_similarity_percent if min_similarity_percent is not None else min_relevance_percent
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            should_reconstruct = reconstruct_overlapping_chunks or kwargs.get('reconstruct_chunks', False)
            should_group = group_by_document or kwargs.get('group_by_document', False)

            # When grouping, `top_k` is a document budget. Over-fetch chunks so
            # we still return `top_k` distinct documents after aggregation.
            if should_group:
                chunk_fetch_k = self._resolve_chunk_fetch_k(top_k)
            elif should_reconstruct:
                chunk_fetch_k = top_k * 3
            else:
                chunk_fetch_k = top_k * 3

            # 1. Fetch Dense Vector Results (without early false-cutoff)
            dense_results = self.query(query_text, top_k=chunk_fetch_k, min_relevance_percent=0.0)

            # 2. Fetch BM25 Lexical Results
            bm25_retriever = BM25Retriever(self.conn)
            bm25_results = bm25_retriever.search(query_text, top_k=chunk_fetch_k, min_relevance_percent=0.0)

            # 3. Fuse Results with Score-Calibrated Reciprocal Rank Fusion
            fused = reciprocal_rank_fusion(
                ranked_lists=[dense_results, bm25_results],
                weights=[dense_weight, bm25_weight],
                k=rrf_k,
                top_k=chunk_fetch_k,
                min_relevance_percent=threshold
            )

            if should_group:
                return self.group_results_by_document(fused, top_k_docs=top_k if top_k > 0 else None)
            if should_reconstruct:
                reconstructed = self.reconstruct_overlapping_chunks(fused, add_metadata=add_metadata)
                return reconstructed[:top_k]
            return fused

    @staticmethod
    def _resolve_chunk_fetch_k(top_k_docs: int, minimum_fetch: int = 100, multiplier: int = 20) -> int:
        """
        Translates a document-level `top_k` budget into a chunk-level retrieval cap.

        When grouping, we need enough chunk candidates to guarantee we can surface
        `top_k_docs` DISTINCT documents even if the top chunks clump onto one file.
        The heuristic: fetch `max(minimum_fetch, top_k_docs * multiplier)` chunks.
        A `top_k_docs <= 0` means "all documents", signalled by returning 0
        (the downstream query interprets 0 as "no cap").
        """
        if top_k_docs <= 0:
            return 0
        return max(minimum_fetch, top_k_docs * multiplier)

    @staticmethod
    def _extract_document_head_snippet(full_text: Optional[str], max_chars: int = 500) -> str:
        """
        Returns a compact, single-line snapshot of the first `max_chars` of a document.
        Used to hint title / authors / abstract to callers when structured metadata
        was never indexed for the document (LLM-less fallback).
        """
        if not full_text:
            return ""
        import re as _re
        head = full_text.lstrip()[:max_chars]
        return _re.sub(r'\s+', ' ', head).strip()

    @staticmethod
    def _parse_chunk_level_metadata(chunk_tags: Optional[str]) -> Optional[Dict[str, Any]]:
        """
        Extracts PARSED-mode breadcrumb metadata (`_metadata`) from a chunk's `tags` column.

        The `tags` field may hold:
        - `None` / empty → returns `None`.
        - A plain comma-separated tag string (e.g. `"foo,bar"`) → returns `None`.
        - A JSON envelope `{"_metadata": {...}, "_tags": [...]}` written by
          `DocMetadataMode.PARSED` → returns the inner dict (title / authors /
          abstract / path / chapter / section / subsection …).

        Tolerant by design: any malformed input is silently ignored so a legacy
        plain tag string never breaks metadata extraction.
        """
        if not chunk_tags:
            return None
        try:
            envelope = json.loads(chunk_tags)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if not isinstance(envelope, dict):
            return None
        inner = envelope.get("_metadata")
        return inner if isinstance(inner, dict) and inner else None

    def group_results_by_document(
        self,
        results: List[Dict[str, Any]],
        top_k_docs: Optional[int] = None,
        gap_marker: str = "... (hidden content) ..."
    ) -> List[Dict[str, Any]]:
        """
        Aggregates a flat list of chunk-level query hits into one entry per document.

        Each returned document contains:
        - document_title / file_path / doc_id / document_metadata
        - relevance_score: MAX(chunk relevance) → backward compatible with chunk-level code
        - chunks_found: number of chunks matched for this document
        - chunks: [{"chunk_id", "chunk_seq", "relevance_score", "chunk_text"}, ...] sorted by chunk_seq
        - chunk_text: combined text of matched chunks ordered by chunk_seq, non-contiguous
          gaps replaced with `gap_marker`
        - chunk_seqs: seq list for compatibility with reconstruct_overlapping_chunks output
        - chunk_id / similarity_score / similarity_percent: mirror the top-scoring chunk
          so single-document callers stay drop-in compatible
        - rag_context: ready-to-paste LLM block (title + metadata + fused text)

        Parameters
        ----------
        results : list of chunk-level hits (output of query / hybrid_query / bm25 search)
        top_k_docs : optional cap on the number of documents returned
        gap_marker : string inserted between non-contiguous chunk sequences
        """
        if not results:
            return []

        grouped: Dict[int, List[Dict[str, Any]]] = {}
        for hit in results:
            doc_id = hit.get("doc_id")
            if doc_id is None:
                continue
            grouped.setdefault(int(doc_id), []).append(hit)

        if not grouped:
            return []

        def _rel(h: Dict[str, Any]) -> float:
            return float(h.get("relevance_score", h.get("similarity_percent", 0.0)))

        documents: List[Dict[str, Any]] = []
        for doc_id, hits in grouped.items():
            # Best chunk first, so the representative header mirrors the top hit
            hits_sorted_by_rel = sorted(hits, key=_rel, reverse=True)
            top_hit = hits_sorted_by_rel[0]

            # Sort chronologically for stitched text / RAG context
            hits_chrono = sorted(hits, key=lambda h: int(h.get("chunk_seq", 0)))

            file_path = top_hit.get("file_path", "")
            document_title = Path(file_path).name if file_path else f"Document {doc_id}"
            doc_metadata = top_hit.get("document_metadata")

            # Merge doc-level metadata (documents.metadata column) with
            # PARSED-mode chunk-level breadcrumbs (chunks.tags._metadata).
            # Doc-level always wins on conflicts; chunk-level fills the gaps.
            merged_metadata: Dict[str, Any] = {}
            if isinstance(doc_metadata, dict) and doc_metadata and "error" not in doc_metadata:
                merged_metadata.update(doc_metadata)
            # Look across all hits (top first) for chunk-level metadata; typically
            # every chunk carries the same doc-wide title/authors/abstract.
            for cand in [top_hit] + [h for h in hits_chrono if h is not top_hit]:
                cm = self._parse_chunk_level_metadata(cand.get("chunk_tags"))
                if cm:
                    for key in ("title", "authors", "abstract", "path"):
                        if key in cm and key not in merged_metadata:
                            merged_metadata[key] = cm[key]
                    break

            combined_parts: List[str] = []
            prev_seq: Optional[int] = None
            chunk_entries: List[Dict[str, Any]] = []
            for h in hits_chrono:
                seq = int(h.get("chunk_seq", 0))
                if prev_seq is not None and seq > prev_seq + 1:
                    combined_parts.append(gap_marker)
                # Prefer raw text: query() prepends metadata header into chunk_text,
                # but for a grouped document we synthesize our own unified header.
                text = h.get("raw_chunk_text")
                if text is None:
                    text = h.get("chunk_text", "")
                combined_parts.append(text)
                prev_seq = seq
                chunk_entries.append({
                    "chunk_id": int(h.get("chunk_id", -1)),
                    "chunk_seq": seq,
                    "relevance_score": round(_rel(h), 2),
                    "chunk_text": text,
                    "metadata": self._parse_chunk_level_metadata(h.get("chunk_tags")),
                    "chunk_tags": h.get("chunk_tags"),
                })

            combined_text = "\n".join(combined_parts)
            chunks_found = len(hits_chrono)
            max_rel = round(_rel(top_hit), 2)

            # Unified metadata header for the document.
            # Falls back to a head-of-document snapshot when no structured
            # metadata is available, so callers always get a schematic preview.
            head_snippet = ""
            try:
                full_text = self.reconstruct_document_text(doc_id)
                head_snippet = self._extract_document_head_snippet(full_text)
            except Exception:
                head_snippet = ""

            header_parts: List[str] = [f"--- Document: {document_title} ---"]
            if file_path:
                header_parts.append(f"Path: {file_path}")
            if merged_metadata:
                for kd, vd in merged_metadata.items():
                    header_parts.append(f"{str(kd).title()}: {str(vd)}")
            if head_snippet:
                header_parts.append(f"Head: {head_snippet}")
            header_parts.append(f"Matched Chunks: {chunks_found}")
            header_parts.append("-" * 24 + "\n")
            header = "\n".join(header_parts)

            # Backward-compatible singleton fields
            sim_score = float(top_hit.get("similarity_score", 0.0))

            documents.append({
                "doc_id": doc_id,
                "file_path": file_path,
                "document_title": document_title,
                "metadata_title": merged_metadata.get("title"),
                "head_snippet": head_snippet,
                # Merged doc-level + PARSED chunk-level metadata (empty dict → None)
                "document_metadata": merged_metadata if merged_metadata else doc_metadata,
                # Backward compatible: does not distinguish doc-level from chunk-level
                "relevance_score": max_rel,
                "similarity_percent": max_rel,
                "similarity_score": sim_score,
                # Preserve top chunk's identity for legacy callers
                "chunk_id": chunk_entries[0]["chunk_id"] if chunk_entries else -1,
                "chunk_seq": chunk_entries[0]["chunk_seq"] if chunk_entries else 0,
                # Document-level aggregation
                "chunks_found": chunks_found,
                "chunks": chunk_entries,
                "chunk_seqs": [c["chunk_seq"] for c in chunk_entries],
                "chunk_text": header + combined_text,
                "combined_text": combined_text,
                "rag_context": header + combined_text,
            })

        # Deterministic: highest relevance first, then doc_id as tie-breaker
        documents.sort(key=lambda d: (-d["relevance_score"], d["doc_id"]))
        if top_k_docs is not None and top_k_docs > 0:
            documents = documents[:top_k_docs]
        return documents

    def query_grouped(self, query_text: str, top_k_docs: int = 3, **kwargs) -> List[Dict[str, Any]]:
        """
        Convenience wrapper for `query(..., group_by_document=True)`.
        `top_k_docs` is a DOCUMENT budget, not a chunk budget.
        """
        return self.query(query_text, top_k=top_k_docs, group_by_document=True, **kwargs)

    def hybrid_query_grouped(self, query_text: str, top_k_docs: int = 3, **kwargs) -> List[Dict[str, Any]]:
        """
        Convenience wrapper for `hybrid_query(..., group_by_document=True)`.
        `top_k_docs` is a DOCUMENT budget, not a chunk budget.
        """
        return self.hybrid_query(query_text, top_k=top_k_docs, group_by_document=True, **kwargs)

    def get_vectorization_details(self) -> Optional[Dict[str, Any]]:
         with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None
            info_json = db.get_store_metadata(self.conn, "vectorizer_info")
            return json.loads(info_json) if info_json else None

    def _resolve_deletion_target(self, target: Union[int, str, Path]) -> int:
        """Resolves a ``doc_id`` (int or numeric string) or a path-like target
        (absolute path, path-like string, or basename) to a document id.

        Rationale: callers (AITIANA's data_view) historically pass filenames
        or basenames to ``delete_document_by_id`` even though the underlying
        SQL keys on ``doc_id``. Without resolution the DELETE silently matched
        zero rows, meaning "Delete" did nothing but log a lock acquisition.

        Raises ``SafeStoreError`` if no document matches — resolving to a
        wrong-but-existing id is not attempted, and silently returning 0 is
        impossible from this helper.
        """
        if isinstance(target, bool):
            raise SafeStoreError(f"Cannot delete document: {target!r} is a bool.")
        if isinstance(target, int):
            return target
        if isinstance(target, str):
            stripped = target.strip()
            if stripped.lstrip("-").isdigit():
                return int(stripped)

        if not isinstance(target, (str, Path)):
            raise SafeStoreError(
                f"Cannot delete document: unsupported target type "
                f"{type(target).__name__} ({target!r})."
            )

        self._ensure_connection()
        assert self.conn is not None

        target_str = str(target)
        path_variants: List[str] = []
        for candidate in (
            target_str,
            str(Path(target_str).resolve()) if target_str else "",
            Path(target_str).name,
        ):
            if candidate and candidate not in path_variants:
                path_variants.append(candidate)

        for variant in path_variants:
            row = self.conn.execute(
                "SELECT doc_id FROM documents WHERE file_path = ?", (variant,)
            ).fetchone()
            if row:
                return int(row[0])

        # Last-resort suffix match: handles basename-only callers on paths
        # whose stored form uses a different separator or absolute prefix.
        basename = Path(target_str).name
        if basename:
            row = self.conn.execute(
                "SELECT doc_id FROM documents WHERE file_path LIKE ? LIMIT 1",
                (f"%{basename}",),
            ).fetchone()
            if row:
                return int(row[0])

        raise SafeStoreError(
            f"No document matched target {target!r} "
            f"(tried numeric id, exact path, resolved path, basename suffix)."
        )

    def delete_document_by_id(self, doc_id: Union[int, str, Path]) -> None:
        """Deletes a single document.

        Accepts a numeric ``doc_id`` (int or numeric string), an absolute or
        relative path, or a basename. Resolution is delegated to
        ``_resolve_deletion_target`` so a silent no-op (``affected == 0``)
        is impossible: unresolvable targets raise ``SafeStoreError``.
        """
        with self._instance_lock, self._optional_file_lock_context(f"delete_document: {doc_id}"):
            self._ensure_connection()
            assert self.conn is not None
            resolved_id = self._resolve_deletion_target(doc_id)
            try:
                self.conn.execute("BEGIN")
                cursor = self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (resolved_id,))
                affected = cursor.rowcount
                self.clear_datalake_cache()
                self.conn.commit()
                if affected > 0:
                    ASCIIColors.success(f"Deleted document ID {resolved_id}.")
                else:
                    # Resolution succeeded but the row vanished before delete —
                    # concurrent deletion; do not treat this as a silent success.
                    ASCIIColors.warning(
                        f"Document ID {resolved_id} matched no row at delete time "
                        f"(possibly deleted concurrently)."
                    )
            except sqlite3.Error as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise DatabaseError from e

    def revectorize_database(
        self,
        new_vectorizer_name: str,
        new_vectorizer_config: Optional[Dict[str, Any]] = None,
        batch_size: int = 50
    ) -> None:
        """
        Re-embeds all chunks in the database using a new vectorizer.
        Atomically updates the vectorizer info and all vector records.
        """
        with self._instance_lock, self._optional_file_lock_context("revectorize_database"):
            self._ensure_connection()
            assert self.conn is not None

            ASCIIColors.info(f"Initializing new vectorizer '{new_vectorizer_name}' for re-vectorization...")
            new_vectorizer = self.vectorizer_manager.get_vectorizer(new_vectorizer_name, new_vectorizer_config or {})

            if new_vectorizer.dim is None:
                raise ConfigurationError(f"Vectorizer '{new_vectorizer_name}' has an unknown dimension.")

            # Fetch all chunks
            cursor = self.conn.cursor()
            cursor.execute("SELECT chunk_id, chunk_text, is_encrypted FROM chunks ORDER BY chunk_id ASC")
            all_chunks = cursor.fetchall()

            if not all_chunks:
                ASCIIColors.warning("No chunks found in the database to re-vectorize.")
                return

            ASCIIColors.info(f"Extracting and decrypting {len(all_chunks)} chunks...")
            chunk_ids = []
            texts_to_vectorize = []

            for cid, text_data, is_enc in all_chunks:
                if is_enc:
                    if not self.encryptor.is_enabled:
                        raise EncryptionError("Cannot re-vectorize encrypted chunks without the decryption key.")
                    try:
                        text = self.encryptor.decrypt(text_data)
                    except EncryptionError as e:
                        raise EncryptionError(f"Failed to decrypt chunk {cid} during re-vectorization: {e}")
                else:
                    text = text_data.decode('utf-8') if isinstance(text_data, bytes) else str(text_data)

                chunk_ids.append(cid)
                texts_to_vectorize.append(text)

            # Vectorize in batches
            new_vectors = []
            total = len(texts_to_vectorize)
            for i in range(0, total, batch_size):
                batch = texts_to_vectorize[i:i + batch_size]
                ASCIIColors.info(f"Vectorizing batch {i//batch_size + 1}/{(total//batch_size)+1} ({len(batch)} chunks)...")

                if hasattr(new_vectorizer, 'fit') and not getattr(new_vectorizer, '_fitted', True):
                    new_vectorizer.fit(batch)

                batch_vecs = new_vectorizer.vectorize(batch)
                new_vectors.extend(batch_vecs)

            if len(new_vectors) != total:
                raise VectorizationError(f"Vectorizer returned {len(new_vectors)} vectors, expected {total}.")

            # Atomically update database
            try:
                self.conn.execute("BEGIN")

                # Update vectorizer metadata
                unique_name = self.vectorizer_manager._create_unique_name(new_vectorizer_name, new_vectorizer_config)
                vectorizer_info = {
                    "unique_name": unique_name,
                    "name": new_vectorizer_name,
                    "vectorizer_name": new_vectorizer_name,
                    "vectorizer_config": new_vectorizer_config or {},
                    "dim": new_vectorizer.dim,
                    "dtype": new_vectorizer.dtype.name,
                }
                db.set_store_metadata(self.conn, "vectorizer_info", json.dumps(vectorizer_info))

                # Store new config in store_config
                raw_store_config = db.get_store_metadata(self.conn, "store_config")
                store_config = json.loads(raw_store_config) if raw_store_config else {}
                store_config['vectorizer_name'] = new_vectorizer_name
                store_config['vectorizer_config'] = new_vectorizer_config or {}
                db.set_store_metadata(self.conn, "store_config", json.dumps(store_config))

                # Update vectors
                ASCIIColors.info("Updating vector records in database...")
                for cid, vec in zip(chunk_ids, new_vectors):
                    contiguous_vec = np.ascontiguousarray(vec, dtype=new_vectorizer.dtype)
                    self.conn.execute("UPDATE vectors SET vector_data = ? WHERE chunk_id = ?", (contiguous_vec, cid))

                self.clear_datalake_cache()
                self.conn.commit()

                # Update instance state
                self.vectorizer_name = new_vectorizer_name
                self.vectorizer_config = new_vectorizer_config or {}
                self.vectorizer = new_vectorizer

                ASCIIColors.success(f"Database successfully re-vectorized using '{new_vectorizer_name}'.")

            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise SafeStoreError(f"Failed to commit re-vectorization to database: {e}") from e

    def rechunk_and_vectorize(
        self,
        new_chunk_size: Optional[int] = None,
        new_chunk_overlap: Optional[int] = None,
        new_chunking_strategy: Optional[str] = None,
        new_vectorizer_name: Optional[str] = None,
        new_vectorizer_config: Optional[Dict[str, Any]] = None,
        vectorize_with_metadata: Optional[bool] = None,
        metadata_mode: Optional[Union[str, DocMetadataMode]] = None,
        batch_size: int = 50,
    ) -> Dict[str, Any]:
        """
        Reconstructs every document from the database and re-applies chunking + vectorization
        with new parameters. At least one parameter must be provided, otherwise the call is a no-op.

        Args:
            new_chunk_size: New chunk size (tokens/characters). Defaults to current store value.
            new_chunk_overlap: New chunk overlap. Defaults to current store value.
            new_chunking_strategy: New chunking strategy. Defaults to current store value.
            new_vectorizer_name: New vectorizer name. Defaults to current store value.
            new_vectorizer_config: New vectorizer config. Defaults to current store value.
            vectorize_with_metadata: Whether to prepend document metadata to vector text.
            metadata_mode: Metadata mode for chunk enrichment (e.g., 'parsed').
            batch_size: Batch size for vectorization.

        Returns:
            Dict with summary of changes.
        """
        with self._instance_lock, self._optional_file_lock_context("rechunk_and_vectorize"):
            self._ensure_connection()
            assert self.conn is not None

            # 1. Validate at least one parameter is provided
            if all(p is None for p in [
                new_chunk_size, new_chunk_overlap, new_chunking_strategy,
                new_vectorizer_name, new_vectorizer_config, vectorize_with_metadata
            ]):
                raise ConfigurationError(
                    "rechunk_and_vectorize requires at least one parameter to be specified."
                )

            # 2. Resolve effective parameters
            effective_chunk_size = new_chunk_size if new_chunk_size is not None else self.chunk_size
            effective_chunk_overlap = new_chunk_overlap if new_chunk_overlap is not None else self.chunk_overlap
            effective_chunking_strategy = new_chunking_strategy if new_chunking_strategy is not None else self.chunking_strategy
            effective_vectorize_with_metadata = vectorize_with_metadata if vectorize_with_metadata is not None else True

            if effective_chunk_overlap >= effective_chunk_size:
                raise ConfigurationError(
                    f"chunk_overlap ({effective_chunk_overlap}) must be smaller than chunk_size ({effective_chunk_size})."
                )

            valid_strategies = {
                'character', 'token', 'paragraph', 'semantic', 'recursive',
                'structure', 'markdown', 'contextual', 'late'
            }
            if str(effective_chunking_strategy).lower() not in valid_strategies:
                raise ConfigurationError(
                    f"Unknown chunking strategy: '{effective_chunking_strategy}'. "
                    f"Valid: {sorted(valid_strategies)}"
                )

            # 3. Resolve vectorizer
            vectorizer_changed = (new_vectorizer_name is not None or new_vectorizer_config is not None)
            if vectorizer_changed:
                effective_vectorizer_name = new_vectorizer_name if new_vectorizer_name is not None else self.vectorizer_name
                effective_vectorizer_config = new_vectorizer_config if new_vectorizer_config is not None else self.vectorizer_config
                ASCIIColors.info(f"Initializing new vectorizer '{effective_vectorizer_name}'...")
                new_vectorizer = self.vectorizer_manager.get_vectorizer(
                    effective_vectorizer_name, effective_vectorizer_config
                )
            else:
                effective_vectorizer_name = self.vectorizer_name
                effective_vectorizer_config = self.vectorizer_config
                new_vectorizer = self.vectorizer

            # 4. Resolve tokenizer for chunking
            tokenizer_for_chunking = None
            if str(effective_chunking_strategy).lower() in ('token', 'paragraph', 'semantic', 'recursive'):
                tokenizer_for_chunking = new_vectorizer.get_tokenizer()
                if tokenizer_for_chunking is None:
                    if self.custom_tokenizer is not None:
                        tokenizer_for_chunking = get_tokenizer(self.custom_tokenizer)
                    else:
                        tokenizer_for_chunking = get_tokenizer({"name": "tiktoken", "model": "cl100k_base"})

            # 5. Fetch all documents
            cursor = self.conn.cursor()
            cursor.execute("SELECT doc_id, file_path, metadata, is_encrypted FROM documents ORDER BY doc_id ASC")
            all_docs = cursor.fetchall()

            if not all_docs:
                ASCIIColors.warning("No documents found in the database to rechunk.")
                return {"documents_processed": 0, "chunks_created": 0}

            ASCIIColors.info(f"Reconstructing {len(all_docs)} documents before rechunking...")

            # 6. Reconstruct all documents BEFORE deleting anything
            reconstructed_docs = []
            for doc_id, path_bytes, meta_bytes, is_enc in all_docs:
                full_text = self.reconstruct_document_text(doc_id)
                if full_text is None:
                    ASCIIColors.warning(f"Could not reconstruct document {doc_id}, skipping.")
                    continue

                meta_dict = None
                if meta_bytes:
                    decrypted_meta = self._decrypt_payload(meta_bytes, bool(is_enc), "Encrypted Metadata")
                    if decrypted_meta:
                        try:
                            meta_dict = json.loads(decrypted_meta)
                        except Exception:
                            meta_dict = None

                reconstructed_docs.append({
                    "doc_id": doc_id,
                    "file_path": path_bytes.decode('utf-8', errors='ignore'),
                    "full_text": full_text,
                    "metadata": meta_dict,
                })

            if not reconstructed_docs:
                ASCIIColors.warning("No documents could be reconstructed.")
                return {"documents_processed": 0, "chunks_created": 0}

            # 7. Clear existing chunks and vectors (keep documents)
            try:
                self.conn.execute("BEGIN")
                self.conn.execute("DELETE FROM vectors")
                self.conn.execute("DELETE FROM chunks")
                try:
                    self.conn.execute("DELETE FROM chunks_fts")
                except Exception:
                    pass
                self.conn.commit()
            except Exception as e:
                if self.conn.in_transaction:
                    self.conn.rollback()
                raise SafeStoreError(f"Failed to clear existing chunks: {e}") from e

            # 8. Re-chunk and re-vectorize each document
            total_chunks = 0
            processed_docs = 0
            failed_docs = 0

            for doc_info in reconstructed_docs:
                doc_id = doc_info["doc_id"]
                full_text = doc_info["full_text"]
                metadata = doc_info["metadata"]

                if not full_text or not full_text.strip():
                    continue

                try:
                    cleaned_text = self.text_cleaner(full_text)

                    raw_chunks_data = chunking.generate_chunks(
                        text=cleaned_text,
                        strategy=effective_chunking_strategy,
                        chunk_size=effective_chunk_size,
                        chunk_overlap=effective_chunk_overlap,
                        expand_before=self.expand_before,
                        expand_after=self.expand_after,
                        tokenizer=tokenizer_for_chunking,
                        vectorizer_fn=new_vectorizer.vectorize if str(effective_chunking_strategy).lower() == 'semantic' else None,
                        **self.chunking_kwargs
                    )

                    valid_chunks = [c for c in raw_chunks_data if c[0] and c[0].strip()]
                    if not valid_chunks:
                        continue

                    vector_texts = [c[0] for c in valid_chunks]
                    storage_texts = [c[1] for c in valid_chunks]

                    if effective_vectorize_with_metadata and metadata:
                        metadata_string = "--- Document Context ---\n" + "\n".join(
                            f"{str(k).title()}: {str(v)}" for k, v in metadata.items()
                        ) + "\n------------------------\n\n"
                        vector_texts = [metadata_string + t for t in vector_texts]

                    if hasattr(new_vectorizer, 'fit') and hasattr(new_vectorizer, '_fitted') and not new_vectorizer._fitted:
                        new_vectorizer.fit(vector_texts)

                    vectors = []
                    for i in range(0, len(vector_texts), batch_size):
                        batch = vector_texts[i:i + batch_size]
                        batch_vecs = new_vectorizer.vectorize(batch)
                        vectors.extend(batch_vecs)

                    if len(vectors) != len(valid_chunks):
                        raise VectorizationError(
                            f"Vectorizer returned {len(vectors)} vectors, expected {len(valid_chunks)}."
                        )

                    # Optional parsed metadata enrichment
                    parsed_parser = None
                    if metadata_mode is not None and DocMetadataMode.resolve(metadata_mode) is DocMetadataMode.PARSED:
                        try:
                            parsed_parser = chunking.build_metadata_parser(cleaned_text, doc_info["file_path"])
                        except Exception as e:
                            ASCIIColors.warning(f"Parsed metadata extraction failed for doc {doc_id}: {e}")

                    if not self.conn.in_transaction:
                        self.conn.execute("BEGIN")

                    find_cursor = 0
                    for i, storage_text in enumerate(storage_texts):
                        chunk_tags = None
                        if parsed_parser is not None and not self.encryptor.is_enabled:
                            start = cleaned_text.find(storage_text, find_cursor)
                            if start == -1:
                                start = cleaned_text.find(storage_text)
                            if start != -1:
                                find_cursor = start + len(storage_text)
                                chunk_meta = parsed_parser.enrich(start, start + len(storage_text))
                                chunk_tags = json.dumps({"_metadata": chunk_meta})

                        t_store = self.encryptor.encrypt(storage_text) if self.encryptor.is_enabled else storage_text
                        cid = db.add_chunk_record(
                            self.conn, doc_id, t_store, 0, 0, i,
                            tags=chunk_tags, is_encrypted=self.encryptor.is_enabled
                        )
                        db.add_vector_record(
                            self.conn, cid,
                            np.ascontiguousarray(vectors[i], dtype=new_vectorizer.dtype)
                        )

                    self.conn.commit()
                    total_chunks += len(valid_chunks)
                    processed_docs += 1

                except Exception as e:
                    if self.conn.in_transaction:
                        self.conn.rollback()
                    ASCIIColors.error(f"Failed to rechunk document {doc_id}: {e}")
                    failed_docs += 1
                    continue

            # 9. Update store config and vectorizer info atomically
            try:
                self.conn.execute("BEGIN")

                if vectorizer_changed:
                    unique_name = self.vectorizer_manager._create_unique_name(
                        effective_vectorizer_name, effective_vectorizer_config
                    )
                    vectorizer_info = {
                        "unique_name": unique_name,
                        "name": effective_vectorizer_name,
                        "vectorizer_name": effective_vectorizer_name,
                        "vectorizer_config": effective_vectorizer_config,
                        "dim": new_vectorizer.dim,
                        "dtype": new_vectorizer.dtype.name,
                    }
                    db.set_store_metadata(self.conn, "vectorizer_info", json.dumps(vectorizer_info))

                raw_store_config = db.get_store_metadata(self.conn, "store_config")
                store_config = json.loads(raw_store_config) if raw_store_config else {}
                store_config['chunk_size'] = effective_chunk_size
                store_config['chunk_overlap'] = effective_chunk_overlap
                store_config['chunking_strategy'] = effective_chunking_strategy
                if vectorizer_changed:
                    store_config['vectorizer_name'] = effective_vectorizer_name
                    store_config['vectorizer_config'] = effective_vectorizer_config
                db.set_store_metadata(self.conn, "store_config", json.dumps(store_config))

                self.clear_datalake_cache()
                self.conn.commit()
            except Exception as e:
                if self.conn.in_transaction:
                    self.conn.rollback()
                raise SafeStoreError(f"Failed to update store config: {e}") from e

            # 10. Update instance state
            self.chunk_size = effective_chunk_size
            self.chunk_overlap = effective_chunk_overlap
            self.chunking_strategy = effective_chunking_strategy
            if vectorizer_changed:
                self.vectorizer_name = effective_vectorizer_name
                self.vectorizer_config = effective_vectorizer_config
                self.vectorizer = new_vectorizer
                self.tokenizer_for_chunking = tokenizer_for_chunking

            ASCIIColors.success(
                f"Rechunked and re-vectorized {processed_docs} documents into {total_chunks} chunks."
                + (f" ({failed_docs} failed)" if failed_docs else "")
            )

            return {
                "documents_processed": processed_docs,
                "documents_failed": failed_docs,
                "chunks_created": total_chunks,
                "chunk_size": effective_chunk_size,
                "chunk_overlap": effective_chunk_overlap,
                "chunking_strategy": effective_chunking_strategy,
                "vectorizer_name": effective_vectorizer_name,
            }

    def export_database(self, output_path: Union[str, Path], decrypt: bool = False) -> None:
        """
        Exports the entire database state to a portable JSON file.
        If decrypt is True, encrypted chunks and metadata are exported as plaintext.
        """
        with self._instance_lock, self._optional_file_lock_context("export_database"):
            self._ensure_connection()
            assert self.conn is not None

            if decrypt and not self.encryptor.is_enabled:
                # Check if there is actually encrypted data
                cursor = self.conn.execute("SELECT 1 FROM chunks WHERE is_encrypted = 1 LIMIT 1")
                if cursor.fetchone():
                    raise EncryptionError("Cannot export decrypted data: encryption key not provided.")

            export_data = {
                "version": "3.6.0",
                "metadata": {},
                "documents": [],
                "chunks": [],
                "vectors": [],
                "graph_nodes": [],
                "graph_relationships": [],
                "node_chunk_links": []
            }

            original_factory = self.conn.text_factory
            self.conn.text_factory = bytes
            cursor = self.conn.cursor()

            try:
                # Metadata
                cursor.execute("SELECT key, value FROM store_metadata")
                for k, v in cursor.fetchall():
                    export_data["metadata"][k.decode('utf-8')] = v.decode('utf-8')

                # Documents
                cursor.execute("SELECT doc_id, file_path, file_hash, full_text, metadata, is_encrypted, added_timestamp FROM documents")
                for row in cursor.fetchall():
                    doc_id, path_b, hash_b, text_b, meta_b, is_enc, ts = row
                    full_text = self._decrypt_payload(text_b, bool(is_enc), "Encrypted Document") if decrypt else (text_b.decode('utf-8') if text_b else None)
                    metadata = self._decrypt_payload(meta_b, bool(is_enc), "Encrypted Metadata") if decrypt else (meta_b.decode('utf-8') if meta_b else None)

                    export_data["documents"].append({
                        "doc_id": doc_id,
                        "file_path": path_b.decode('utf-8'),
                        "file_hash": hash_b.decode('utf-8') if hash_b else None,
                        "full_text": full_text,
                        "metadata": metadata,
                        "is_encrypted": bool(is_enc) if not decrypt else False,
                        "added_timestamp": ts.decode('utf-8') if isinstance(ts, bytes) else ts
                    })

                # Chunks
                cursor.execute("SELECT chunk_id, doc_id, chunk_text, start_pos, end_pos, chunk_seq, tags, is_encrypted, encryption_metadata, graph_processed_at FROM chunks")
                for row in cursor.fetchall():
                    cid, did, text_b, start, end, seq, tags_b, is_enc, enc_meta_b, gpa = row
                    text = self._decrypt_payload(text_b, bool(is_enc), "Encrypted Chunk") if decrypt else (text_b.decode('utf-8') if text_b else "")

                    export_data["chunks"].append({
                        "chunk_id": cid,
                        "doc_id": did,
                        "chunk_text": text,
                        "start_pos": start,
                        "end_pos": end,
                        "chunk_seq": seq,
                        "tags": tags_b.decode('utf-8') if tags_b else None,
                        "is_encrypted": bool(is_enc) if not decrypt else False,
                        "encryption_metadata": enc_meta_b.decode('utf-8') if enc_meta_b else None,
                        "graph_processed_at": gpa.decode('utf-8') if isinstance(gpa, bytes) else gpa
                    })

                # Vectors
                cursor.execute("SELECT chunk_id, vector_data FROM vectors")
                for cid, v_blob in cursor.fetchall():
                    export_data["vectors"].append({
                        "chunk_id": cid,
                        "vector_data": base64.b64encode(v_blob).decode('utf-8')
                    })

                # Graph Nodes
                cursor.execute("SELECT node_id, node_label, node_properties, unique_signature, node_vector FROM graph_nodes")
                for nid, label, props, sig, vec_blob in cursor.fetchall():
                    export_data["graph_nodes"].append({
                        "node_id": nid,
                        "node_label": label,
                        "node_properties": props,
                        "unique_signature": sig,
                        "node_vector": base64.b64encode(vec_blob).decode('utf-8') if vec_blob else None
                    })

                # Graph Relationships
                cursor.execute("SELECT relationship_id, source_node_id, target_node_id, relationship_type, relationship_properties FROM graph_relationships")
                for rid, src, tgt, rtype, props in cursor.fetchall():
                    export_data["graph_relationships"].append({
                        "relationship_id": rid,
                        "source_node_id": src,
                        "target_node_id": tgt,
                        "relationship_type": rtype,
                        "relationship_properties": props
                    })

                # Node Chunk Links
                cursor.execute("SELECT node_id, chunk_id FROM node_chunk_links")
                for nid, cid in cursor.fetchall():
                    export_data["node_chunk_links"].append({
                        "node_id": nid,
                        "chunk_id": cid
                    })

                out_path = Path(output_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(export_data, indent=2), encoding='utf-8')
                ASCIIColors.success(f"Database successfully exported to {out_path}")

            finally:
                self.conn.text_factory = original_factory

    @classmethod
    def import_database(
        cls,
        input_path: Union[str, Path],
        db_path: Union[str, Path],
        decryption_key: Optional[str] = None,
        encryption_key: Optional[str] = None,
        **kwargs
    ) -> "SafeStore":
        """
        Imports a database state from a JSON export file.
        If the data is encrypted, decryption_key must be provided.
        If encryption_key is provided, the new database will be encrypted.
        """
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileHandlingError(f"Import file not found: {in_path}")

        try:
            export_data = json.loads(in_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as e:
            raise SafeStoreError(f"Invalid import file format: {e}")

        # Initialize new store
        store = cls(db_path=db_path, encryption_key=encryption_key, **kwargs)

        with store._instance_lock, store._optional_file_lock_context("import_database"):
            store._ensure_connection()
            assert store.conn is not None

            try:
                store.conn.execute("BEGIN")
                cursor = store.conn.cursor()

                # Import Metadata
                for k, v in export_data.get("metadata", {}).items():
                    db.set_store_metadata(store.conn, k, v)

                # Import Documents
                doc_id_map = {}
                for doc in export_data.get("documents", []):
                    full_text = doc["full_text"]
                    metadata = doc["metadata"]
                    is_enc = doc["is_encrypted"]

                    if is_enc and decryption_key:
                        temp_enc = Encryptor(decryption_key)
                        full_text = temp_enc.decrypt(full_text.encode('utf-8')) if full_text else None
                        metadata = temp_enc.decrypt(metadata.encode('utf-8')) if metadata else None
                        is_enc = False

                    # Re-encrypt if target store has encryption
                    final_is_enc = store.encryptor.is_enabled
                    t_store = store.encryptor.encrypt(full_text) if final_is_enc and full_text else full_text
                    m_store = store.encryptor.encrypt(metadata) if final_is_enc and metadata else metadata

                    cursor.execute(
                        "INSERT INTO documents (file_path, file_hash, full_text, metadata, is_encrypted, added_timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                        (doc["file_path"], doc["file_hash"], t_store, m_store, 1 if final_is_enc else 0, doc["added_timestamp"])
                    )
                    doc_id_map[doc["doc_id"]] = cursor.lastrowid

                # Import Chunks
                chunk_id_map = {}
                for chunk in export_data.get("chunks", []):
                    text = chunk["chunk_text"]
                    is_enc = chunk["is_encrypted"]

                    if is_enc and decryption_key:
                        temp_enc = Encryptor(decryption_key)
                        text = temp_enc.decrypt(text.encode('utf-8'))
                        is_enc = False

                    final_is_enc = store.encryptor.is_enabled
                    t_store = store.encryptor.encrypt(text) if final_is_enc else text

                    cursor.execute(
                        "INSERT INTO chunks (doc_id, chunk_text, start_pos, end_pos, chunk_seq, tags, is_encrypted, encryption_metadata, graph_processed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (doc_id_map[chunk["doc_id"]], t_store, chunk["start_pos"], chunk["end_pos"], chunk["chunk_seq"], chunk["tags"], 1 if final_is_enc else 0, chunk["encryption_metadata"], chunk["graph_processed_at"])
                    )
                    new_cid = cursor.lastrowid
                    chunk_id_map[chunk["chunk_id"]] = new_cid

                    # Sync FTS5
                    try:
                        cursor.execute("INSERT INTO chunks_fts(rowid, chunk_text) VALUES (?, ?)", (new_cid, text))
                    except Exception:
                        pass

                # Import Vectors
                for vec in export_data.get("vectors", []):
                    if vec["chunk_id"] in chunk_id_map:
                        v_blob = base64.b64decode(vec["vector_data"])
                        cursor.execute("INSERT INTO vectors (chunk_id, vector_data) VALUES (?, ?)", (chunk_id_map[vec["chunk_id"]], v_blob))

                # Import Graph Nodes
                node_id_map = {}
                for node in export_data.get("graph_nodes", []):
                    vec_blob = base64.b64decode(node["node_vector"]) if node["node_vector"] else None
                    cursor.execute(
                        "INSERT INTO graph_nodes (node_label, node_properties, unique_signature, node_vector) VALUES (?, ?, ?, ?)",
                        (node["node_label"], node["node_properties"], node["unique_signature"], vec_blob)
                    )
                    node_id_map[node["node_id"]] = cursor.lastrowid

                # Import Graph Relationships
                for rel in export_data.get("graph_relationships", []):
                    if rel["source_node_id"] in node_id_map and rel["target_node_id"] in node_id_map:
                        cursor.execute(
                            "INSERT INTO graph_relationships (source_node_id, target_node_id, relationship_type, relationship_properties) VALUES (?, ?, ?, ?)",
                            (node_id_map[rel["source_node_id"]], node_id_map[rel["target_node_id"]], rel["relationship_type"], rel["relationship_properties"])
                        )

                # Import Node Chunk Links
                for link in export_data.get("node_chunk_links", []):
                    if link["node_id"] in node_id_map and link["chunk_id"] in chunk_id_map:
                        cursor.execute(
                            "INSERT INTO node_chunk_links (node_id, chunk_id) VALUES (?, ?)",
                            (node_id_map[link["node_id"]], chunk_id_map[link["chunk_id"]])
                        )

                store.conn.commit()
                ASCIIColors.success(f"Database successfully imported from {in_path}")
                return store

            except Exception as e:
                if store.conn.in_transaction: store.conn.rollback()
                store.close()
                Path(db_path).unlink(missing_ok=True)
                raise SafeStoreError(f"Database import failed: {e}") from e

    def delete_document_by_path(self, file_path: Union[str, Path]) -> None:
        _path_or_id = str(Path(file_path).resolve() if isinstance(file_path, Path) else file_path)
        with self._instance_lock, self._optional_file_lock_context(f"delete_document: {_path_or_id}"):
            self._ensure_connection()
            assert self.conn is not None
            res = self.conn.execute("SELECT doc_id FROM documents WHERE file_path = ?", (_path_or_id,)).fetchone()
            if res:
                self.delete_document_by_id(res[0])
            else:
                ASCIIColors.warning(f"Document '{_path_or_id}' not found.")

    class _NullProgressBar:
        """No-op stand-in for tqdm when progress is disabled or tqdm is unavailable."""
        def update(self, n: int = 1) -> None:
            pass
        def close(self) -> None:
            pass
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            self.close()

    @classmethod
    def _make_progress_bar(cls, total: int, description: str, enabled: Optional[bool] = None):
        """Returns a tqdm-compatible bar honouring TTY detection and tqdm availability.

        - ``enabled=None`` auto-detects: bars appear only when ``sys.stderr`` is a TTY.
        - ``enabled=False`` forces a silent no-op bar (GUI, CI, tests, redirection).
        - ``enabled=True`` forces a bar when ``tqdm`` is importable.
        """
        if enabled is None:
            enabled = sys.stderr.isatty()
        if enabled:
            try:
                from tqdm import tqdm as _tqdm
                return _tqdm(total=total, desc=description, unit="doc", leave=True)
            except ImportError:
                ASCIIColors.debug("tqdm not installed; progress bar disabled.")
        return cls._NullProgressBar()

    def _delete_documents_iter(self, doc_ids: List[int]):
        """Yields ``(completed, total, doc_id, error)`` once per document.

        Per-document exceptions are captured (not raised) so a single failure
        cannot abort a batch. Callers are expected to surface ``error`` values.
        """
        total = len(doc_ids)
        for idx, doc_id in enumerate(doc_ids, start=1):
            error: Optional[Exception] = None
            try:
                self.delete_document_by_id(doc_id)
            except Exception as exc:
                error = exc
            yield idx, total, doc_id, error

    def delete_documents(
        self,
        doc_ids: List[int],
        show_progress: Optional[bool] = None
    ) -> Dict[str, Any]:
        """Deletes multiple documents by ID with a live progress bar.

        Parameters
        ----------
        doc_ids :
            Document IDs to delete. Duplicates are collapsed; order preserved.
        show_progress :
            ``None`` (default) auto-detects TTY on ``sys.stderr``; ``True``
            forces a bar when tqdm is available; ``False`` forces a silent bar.

        Returns
        -------
        dict with keys ``total``, ``deleted``, ``failed``, ``errors``.
        Each entry of ``errors`` is ``{"doc_id": int, "error": str}``.
        """
        # Dedupe while preserving order so callers can pass ad-hoc lists.
        unique_ids: List[int] = []
        seen: set = set()
        for d in doc_ids:
            di = int(d)
            if di not in seen:
                seen.add(di)
                unique_ids.append(di)

        total = len(unique_ids)
        if total == 0:
            return {"total": 0, "deleted": 0, "failed": 0, "errors": []}

        deleted = 0
        errors: List[Dict[str, Any]] = []

        bar = self._make_progress_bar(total, "Deleting documents", enabled=show_progress)
        try:
            for _completed, _total, doc_id, error in self._delete_documents_iter(unique_ids):
                if error is None:
                    deleted += 1
                else:
                    ASCIIColors.warning(f"Failed to delete document ID {doc_id}: {error}")
                    errors.append({"doc_id": doc_id, "error": str(error)})
                bar.update(1)
        finally:
            bar.close()

        return {
            "total": total,
            "deleted": deleted,
            "failed": len(errors),
            "errors": errors,
        }

    def delete_documents_by_paths(
        self,
        file_paths: List[Union[str, Path]],
        show_progress: Optional[bool] = None
    ) -> Dict[str, Any]:
        """Deletes documents by path or basename, resolving each to a ``doc_id``.

        Accepts absolute paths, path-like strings, or basenames. Unmatched
        entries are reported under ``missing_paths`` and do not fail the batch.
        """
        self._ensure_connection()
        assert self.conn is not None

        resolved_ids: List[int] = []
        missing_paths: List[str] = []
        for p in file_paths:
            try:
                resolved_ids.append(self._resolve_deletion_target(p))
            except SafeStoreError:
                missing_paths.append(str(p))

        result = self.delete_documents(resolved_ids, show_progress=show_progress)
        result["missing_paths"] = missing_paths
        return result

    def list_documents(self) -> List[Dict[str, Any]]:
            with self._instance_lock:
                self._ensure_connection()
                assert self.conn is not None
                docs = []
                original_factory = self.conn.text_factory
                self.conn.text_factory = bytes
                rows = self.conn.execute("SELECT doc_id, file_path, file_hash, added_timestamp, metadata, is_encrypted, encrypted_path FROM documents").fetchall()
                self.conn.text_factory = original_factory

                for r in rows:
                    doc_id, file_path_bytes, file_hash_bytes, ts, meta_blob, is_enc, enc_path_blob = r

                    raw_p = file_path_bytes.decode('utf-8')
                    if is_enc:
                        if self.encryptor.is_enabled and enc_path_blob:
                            try: resolved_path = self.encryptor.decrypt(enc_path_blob)
                            except Exception: resolved_path = f"[Encrypted Document #{doc_id}]"
                        else:
                            resolved_path = f"[Encrypted Document #{doc_id}]"
                    else:
                        resolved_path = raw_p

                    meta_dict = None
                    if meta_blob:
                        if is_enc:
                            if self.encryptor.is_enabled:
                                try:
                                    meta_json = self.encryptor.decrypt(meta_blob)
                                    meta_dict = json.loads(meta_json)
                                except Exception:
                                    meta_dict = {"error": "Failed to decrypt metadata"}
                            else:
                                meta_dict = {"error": "Encrypted metadata - key unavailable"}
                        else:
                            try: meta_dict = json.loads(meta_blob.decode('utf-8'))
                            except Exception: meta_dict = {}

                    ts_clean = ts.decode('utf-8', errors='ignore') if isinstance(ts, bytes) else str(ts)
                    docs.append({
                        "doc_id": doc_id,
                        "file_path": resolved_path,
                        "file_hash": file_hash_bytes.decode('utf-8') if file_hash_bytes else None,
                        "added_timestamp": ts_clean,
                        "metadata": meta_dict,
                        "is_encrypted": bool(is_enc),
                        "chunk_count": db.count_chunks_by_document(self.conn, doc_id),
                    })
                return docs

    def vectorize_text(self, text_to_vectorize: str):
        self._ensure_connection()
        assert self.vectorizer is not None
        return self.vectorizer.vectorize([text_to_vectorize])

    def list_vectorization_methods(self) -> List[Dict[str, Any]]:
        self._ensure_connection()
        assert self.conn is not None
        cursor = self.conn.execute("SELECT 1 FROM vectors LIMIT 1")
        if cursor.fetchone() is None:
            return []
        return [{
            "method_id": 0,
            "method_name": self.vectorizer_name,
            "method_type": "sentence_transformer" if self.vectorizer_name == 'st' else self.vectorizer_name,
            "vector_dim": self.vectorizer.dim,
            "vector_dtype": self.vectorizer.dtype.name,
            "params": {}
        }]

    def _decrypt_payload(self, data: Optional[bytes], is_encrypted: bool, fallback_label: str = "Encrypted") -> Optional[str]:
        """Helper to decrypt byte blobs safely or decode UTF-8."""
        if data is None:
            return None
        if not is_encrypted:
            return data.decode('utf-8', errors='ignore')
        if not self.encryptor.is_enabled:
            return f"[{fallback_label} - Key Unavailable]"
        try:
            return self.encryptor.decrypt(data)
        except EncryptionError:
            return f"[{fallback_label} - Decryption Failed]"

    def reconstruct_document_text(self, file_path_or_id: Union[str, Path, int]) -> Optional[str]:
        """Reconstructs the full document text by doc_id or path, decrypting safely."""
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            doc_id: Optional[int] = None
            if isinstance(file_path_or_id, int):
                doc_id = file_path_or_id
            else:
                _path_or_id = str(Path(file_path_or_id).resolve() if isinstance(file_path_or_id, Path) else file_path_or_id)
                doc_id = db.get_document_id_by_path(self.conn, _path_or_id)

            if doc_id is None:
                return None

            doc_row = db.get_document_record_by_id(self.conn, doc_id)
            if not doc_row:
                return None

            doc_id_val, path_bytes, hash_bytes, full_text_bytes, meta_bytes, doc_enc, ts = doc_row[:7]
            if full_text_bytes:
                decrypted_full = self._decrypt_payload(full_text_bytes, bool(doc_enc), "Encrypted Document")
                if decrypted_full and not decrypted_full.startswith("[Encrypted"):
                    return decrypted_full

            # Fallback: Assemble from sequentially ordered chunks
            sql = "SELECT chunk_text, is_encrypted FROM chunks WHERE doc_id = ? ORDER BY chunk_seq ASC"
            original_factory = self.conn.text_factory
            self.conn.text_factory = bytes
            rows = self.conn.execute(sql, (doc_id,)).fetchall()
            self.conn.text_factory = original_factory

            if not rows:
                return ""

            decrypted_chunks = [self._decrypt_payload(chunk_b, bool(c_enc), "Encrypted Chunk") or "" for chunk_b, c_enc in rows]
            return "\n".join(decrypted_chunks)

    def query_full_documents(
        self,
        query_text: str,
        top_k_docs: int = 3,
        search_mode: Literal['dense', 'bm25', 'hybrid'] = 'hybrid',
        top_k_chunks: int = 20,
        min_relevance_percent: float = 0.0,
        min_similarity_percent: Optional[float] = None,
        include_hit_chunks: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Queries chunks across the database, aggregates hits by document, and returns the
        highest-scoring documents along with their complete reconstructed full text.
        Excludes documents whose aggregated relevance score is below min_relevance_percent.
        """
        threshold = min_similarity_percent if min_similarity_percent is not None else min_relevance_percent
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            # Retrieve candidate chunks with a relaxed pre-filter so document-level aggregation can evaluate properly
            chunk_retrieval_floor = max(0.0, threshold - 20.0) if threshold > 0 else 0.0

            if search_mode == 'hybrid':
                chunk_hits = self.hybrid_query(query_text, top_k=top_k_chunks * 2, min_relevance_percent=chunk_retrieval_floor)
            elif search_mode == 'bm25':
                bm25_retriever = BM25Retriever(self.conn)
                chunk_hits = bm25_retriever.search(query_text, top_k=top_k_chunks * 2, min_relevance_percent=chunk_retrieval_floor)
            elif search_mode == 'dense':
                chunk_hits = self.query(query_text, top_k=top_k_chunks * 2, min_relevance_percent=chunk_retrieval_floor)
            else:
                raise ValueError(f"Unknown search_mode: '{search_mode}'. Supported: 'dense', 'bm25', 'hybrid'.")

            if not chunk_hits:
                return []

            doc_hits_map: Dict[int, List[Dict[str, Any]]] = {}
            doc_path_to_id: Dict[str, int] = {}

            for hit in chunk_hits:
                doc_id = hit.get("doc_id")
                file_path = hit.get("file_path", "")
                if doc_id is None and file_path:
                    if file_path in doc_path_to_id:
                        doc_id = doc_path_to_id[file_path]
                    else:
                        doc_id = db.get_document_id_by_path(self.conn, file_path)
                        if doc_id:
                            doc_path_to_id[file_path] = doc_id

                if doc_id is None:
                    continue

                if doc_id not in doc_hits_map:
                    doc_hits_map[doc_id] = []
                doc_hits_map[doc_id].append(hit)

            scored_documents = []
            for doc_id, hits in doc_hits_map.items():
                grades = [float(h.get("relevance_score", h.get("similarity_percent", 0.0))) for h in hits]
                max_grade = max(grades) if grades else 0.0

                # Composite aggregate relevance grade (0-100 scale)
                agg_grade = min(100.0, max_grade + min(15.0, (len(hits) - 1) * 3.0))
                agg_grade_rounded = round(agg_grade, 2)

                if agg_grade_rounded < threshold:
                    continue

                # Filter matching chunks to those meeting the contextual relevance floor
                filtered_hits = [h for h in hits if float(h.get("relevance_score", h.get("similarity_percent", 0.0))) >= chunk_retrieval_floor]

                scored_documents.append({
                    "doc_id": doc_id,
                    "relevance_score": agg_grade_rounded,
                    "similarity_percent": agg_grade_rounded,
                    "top_chunk_score": round(max_grade, 2),
                    "hit_count": len(hits),
                    "chunk_hits": filtered_hits if filtered_hits else hits
                })

            scored_documents.sort(key=lambda d: d["relevance_score"], reverse=True)
            top_docs = scored_documents[:top_k_docs]

            results = []
            for doc_entry in top_docs:
                doc_id = doc_entry["doc_id"]
                doc_row = db.get_document_record_by_id(self.conn, doc_id)
                if not doc_row:
                    continue

                _, path_bytes, hash_bytes, full_text_bytes, meta_bytes, doc_enc, ts = doc_row[:7]
                file_path = path_bytes.decode('utf-8', errors='ignore')
                full_text = self.reconstruct_document_text(doc_id)

                meta_dict = None
                if meta_bytes:
                    decrypted_meta = self._decrypt_payload(meta_bytes, bool(doc_enc), "Encrypted Metadata")
                    if decrypted_meta:
                        try:
                            meta_dict = json.loads(decrypted_meta)
                        except Exception:
                            meta_dict = {"raw": decrypted_meta}

                cursor = self.conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,))
                total_chunks = cursor.fetchone()[0] or 0

                doc_payload = {
                    "doc_id": doc_id,
                    "file_path": file_path,
                    "document_title": Path(file_path).name,
                    "aggregate_score": doc_entry["relevance_score"],
                    "relevance_score": doc_entry["relevance_score"],
                    "similarity_percent": doc_entry["similarity_percent"],
                    "top_chunk_score": doc_entry["top_chunk_score"],
                    "hit_chunk_count": doc_entry["hit_count"],
                    "total_chunk_count": total_chunks,
                    "full_text": full_text,
                    "metadata": meta_dict,
                    "added_timestamp": ts
                }
                if include_hit_chunks:
                    doc_payload["matching_chunks"] = doc_entry["chunk_hits"]

                results.append(doc_payload)

            return results

    def query_document_content_window(
        self,
        query_text: str,
        top_k_hits: int = 3,
        window_before: int = 1,
        window_after: int = 1,
        search_mode: Literal['dense', 'bm25', 'hybrid'] = 'hybrid',
        min_relevance_percent: float = 0.0,
        min_similarity_percent: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Locates top matching chunks and expands their context window by retrieving
        adjacent preceding and succeeding chunks in sequential order.
        Excludes matches below min_relevance_percent.
        """
        threshold = min_similarity_percent if min_similarity_percent is not None else min_relevance_percent
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            if search_mode == 'hybrid':
                chunk_hits = self.hybrid_query(query_text, top_k=top_k_hits, min_relevance_percent=threshold)
            elif search_mode == 'bm25':
                bm25_retriever = BM25Retriever(self.conn)
                chunk_hits = bm25_retriever.search(query_text, top_k=top_k_hits, min_relevance_percent=threshold)
            elif search_mode == 'dense':
                chunk_hits = self.query(query_text, top_k=top_k_hits, min_relevance_percent=threshold)
            else:
                raise ValueError(f"Unknown search_mode: '{search_mode}'")

            results = []
            for hit in chunk_hits:
                chunk_id = hit.get("chunk_id")
                if chunk_id is None:
                    continue

                cursor = self.conn.cursor()
                cursor.execute("SELECT doc_id, chunk_seq FROM chunks WHERE chunk_id = ?", (chunk_id,))
                c_row = cursor.fetchone()
                if not c_row:
                    continue

                doc_id, target_seq = c_row
                start_seq = max(0, target_seq - window_before)
                end_seq = target_seq + window_after

                window_rows = db.get_document_chunks_by_seq_range(self.conn, doc_id, start_seq, end_seq)
                surrounding_chunks = []
                stitched_parts = []

                for cid, did, chunk_b, start_p, end_p, seq, tags, is_enc in window_rows:
                    decrypted_txt = self._decrypt_payload(chunk_b, bool(is_enc), "Encrypted Chunk") or ""
                    is_target = (seq == target_seq)
                    surrounding_chunks.append({
                        "chunk_id": cid,
                        "chunk_seq": seq,
                        "is_target_hit": is_target,
                        "chunk_text": decrypted_txt
                    })
                    stitched_parts.append(decrypted_txt)

                doc_row = db.get_document_record_by_id(self.conn, doc_id)
                file_path = doc_row[1].decode('utf-8', errors='ignore') if doc_row else hit.get("file_path", "")

                rel_grade = float(hit.get("relevance_score", hit.get("similarity_percent", 0.0)))

                results.append({
                    "target_chunk_id": chunk_id,
                    "target_chunk_seq": target_seq,
                    "doc_id": doc_id,
                    "file_path": file_path,
                    "document_title": Path(file_path).name,
                    "hit_score": hit.get("fused_score", hit.get("similarity_score", hit.get("score", 0.0))),
                    "similarity_percent": rel_grade,
                    "relevance_score": rel_grade,
                    "stitched_window_text": "\n\n".join(stitched_parts),
                    "surrounding_chunks": surrounding_chunks
                })

            return results

    def get_document_content_paginated(
        self,
        doc_id_or_path: Union[int, str, Path],
        page: int = 1,
        page_size: int = 5,
        highlight_chunk_ids: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Returns a paginated slice of chunks for a document, along with pagination metadata
        and continuous stitched page text.
        """
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            doc_id: Optional[int] = None
            if isinstance(doc_id_or_path, int):
                doc_id = doc_id_or_path
            else:
                _path_or_id = str(Path(doc_id_or_path).resolve() if isinstance(doc_id_or_path, Path) else doc_id_or_path)
                doc_id = db.get_document_id_by_path(self.conn, _path_or_id)

            if doc_id is None:
                raise SafeStoreError(f"Document '{doc_id_or_path}' not found.")

            if page < 1:
                page = 1
            if page_size < 1:
                page_size = 5

            offset = (page - 1) * page_size
            rows, total_chunks = db.get_document_chunks_paginated(self.conn, doc_id, offset=offset, limit=page_size)

            total_pages = max(1, (total_chunks + page_size - 1) // page_size)
            highlight_set = set(highlight_chunk_ids or [])

            chunks = []
            stitched_parts = []
            for cid, did, chunk_b, start_p, end_p, seq, tags, is_enc in rows:
                text = self._decrypt_payload(chunk_b, bool(is_enc), "Encrypted Chunk") or ""
                chunks.append({
                    "chunk_id": cid,
                    "chunk_seq": seq,
                    "chunk_text": text,
                    "is_highlighted": cid in highlight_set
                })
                stitched_parts.append(text)

            doc_row = db.get_document_record_by_id(self.conn, doc_id)
            file_path = doc_row[1].decode('utf-8', errors='ignore') if doc_row else ""

            return {
                "doc_id": doc_id,
                "file_path": file_path,
                "document_title": Path(file_path).name,
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
                "total_chunks": total_chunks,
                "has_previous_page": page > 1,
                "has_next_page": page < total_pages,
                "chunks": chunks,
                "stitched_text": "\n\n".join(stitched_parts)
            }

    def _iter_document_chunks(
        self,
        doc_id: int,
        *,
        decrypt: bool = True,
        page_size: int = 500
    ):
        """
        Yield every chunk of a document in `chunk_seq` order as a normalized dict:

        ``{"chunk_id", "chunk_seq", "start_pos", "end_pos", "text",
           "metadata", "tags"}``

        ``metadata`` is the PARSED-mode breadcrumb dict (title/authors/abstract/
        path/chapter/section/subsection), or ``None`` when the chunks were
        indexed without ``DocMetadataMode.PARSED`` (LLM/TITLE_ONLY modes, or a
        plain comma-separated tag string).

        Assumes the caller already holds ``self._instance_lock`` and has
        ensured the connection is live; this helper does not re-acquire locks.
        """
        assert self.conn is not None
        offset = 0
        while True:
            rows, _total = db.get_document_chunks_paginated(
                self.conn, doc_id, offset=offset, limit=page_size
            )
            if not rows:
                break
            for cid, _did, chunk_b, start_p, end_p, seq, tags_raw, is_enc in rows:
                tags_str: Optional[str] = None
                if tags_raw is not None:
                    if isinstance(tags_raw, bytes):
                        try:
                            tags_str = tags_raw.decode("utf-8", errors="ignore")
                        except Exception:
                            tags_str = None
                    else:
                        tags_str = str(tags_raw)

                text = self._decrypt_payload(chunk_b, bool(is_enc), "Encrypted Chunk") if decrypt else ""
                yield {
                    "chunk_id": int(cid),
                    "chunk_seq": int(seq),
                    "start_pos": start_p,
                    "end_pos": end_p,
                    "text": text or "",
                    "metadata": self._parse_chunk_level_metadata(tags_str),
                    "tags": tags_str,
                }
            offset += page_size
            if len(rows) < page_size:
                break

    def _resolve_doc_id(self, doc_id_or_path: Union[int, str, Path]) -> int:
        """
        Resolve an int doc_id or a path-like value to a concrete doc_id.
        Raises ``SafeStoreError`` when no document matches.

        Caller must hold the instance lock and have an open connection.
        """
        assert self.conn is not None
        if isinstance(doc_id_or_path, int) and not isinstance(doc_id_or_path, bool):
            return doc_id_or_path
        if isinstance(doc_id_or_path, str) and doc_id_or_path.strip().lstrip("-").isdigit():
            return int(doc_id_or_path.strip())
        _path_or_id = str(
            Path(doc_id_or_path).resolve()
            if isinstance(doc_id_or_path, Path)
            else doc_id_or_path
        )
        doc_id = db.get_document_id_by_path(self.conn, _path_or_id)
        if doc_id is None:
            raise SafeStoreError(f"Document '{doc_id_or_path}' not found.")
        return int(doc_id)

    def _decrypt_document_metadata(
        self, doc_row: Optional[Tuple], include_metadata: bool
    ) -> Optional[Dict[str, Any]]:
        """Decrypt & parse a document row's metadata blob into a plain dict."""
        if not include_metadata or not doc_row:
            return None
        meta_bytes = doc_row[4]
        if not meta_bytes:
            return None
        doc_is_enc = bool(doc_row[5])
        decrypted = self._decrypt_payload(meta_bytes, doc_is_enc, "Encrypted Metadata")
        if not decrypted or decrypted.startswith("[Encrypted"):
            return None
        try:
            parsed = json.loads(decrypted)
        except (json.JSONDecodeError, TypeError):
            return {"raw": decrypted}
        return parsed if isinstance(parsed, dict) else {"value": parsed}

    def get_document_content(
        self,
        doc_id_or_path: Union[int, str, Path],
        include_metadata: bool = True
    ) -> Dict[str, Any]:
        """
        Return a document's COMPLETE text in a single convenience call.

        Prefers the stored ``documents.full_text`` blob when present (fast path);
        otherwise reconstructs the text by concatenating all chunks in
        ``chunk_seq`` order. Encrypted documents are transparently decrypted via
        the configured encryptor.

        Parameters
        ----------
        doc_id_or_path : int | str | Path
            Document id, absolute path, or path-like identifier.
        include_metadata : bool
            When True (default), attach the decrypted document metadata dict.

        Returns
        -------
        dict with keys ``doc_id``, ``file_path``, ``content``,
        ``chunk_count``, ``metadata``.
        """
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            doc_id = self._resolve_doc_id(doc_id_or_path)
            doc_row = db.get_document_record_by_id(self.conn, doc_id)
            if not doc_row:
                raise SafeStoreError(f"Document '{doc_id_or_path}' not found.")

            _doc_id_val, path_bytes, _hash_b, full_text_bytes, _meta_b, doc_enc, _ts = doc_row[:7]
            file_path = path_bytes.decode("utf-8", errors="ignore") if path_bytes else ""

            content = ""
            if full_text_bytes:
                decrypted_full = self._decrypt_payload(
                    full_text_bytes, bool(doc_enc), "Encrypted Document"
                )
                if decrypted_full and not decrypted_full.startswith("[Encrypted"):
                    content = decrypted_full

            chunk_count = db.count_chunks_by_document(self.conn, doc_id)
            if not content:
                # Fallback: concatenate decrypted chunks in sequential order.
                content = "\n".join(
                    c["text"] for c in self._iter_document_chunks(doc_id, decrypt=True)
                )

            return {
                "doc_id": doc_id,
                "file_path": file_path,
                "content": content,
                "chunk_count": chunk_count,
                "metadata": self._decrypt_document_metadata(doc_row, include_metadata),
            }

    def get_document_structure(
        self, doc_id_or_path: Union[int, str, Path]
    ) -> Dict[str, Any]:
        """
        Return a document's STRUCTURE (outline / table of contents) WITHOUT its
        chunk text.

        The outline is built from PARSED-mode breadcrumbs stored per chunk in the
        ``chunks.tags`` column. Each chunk carries a ``path`` such as
        ``"Intro / 1. Background / 1.2 Details"`` plus ``chapter`` / ``section`` /
        ``subsection``. Chunks are sequence-ordered, so outline entries preserve
        first-occurrence order.

        NOTE: Structural breadcrumbs require indexing the document under
        ``DocMetadataMode.PARSED`` (pass ``metadata_mode="parsed"`` when calling
        ``add_document`` / ``add_text``). Without it, ``mode_available`` is False
        and ``outline`` is empty.

        Returns
        -------
        dict with keys ``doc_id``, ``file_path``, ``title``, ``authors``,
        ``abstract``, ``outline``, ``chunk_count``, ``mode_available``, ``note``.
        Each outline entry is::

            {
                "path": "Intro / 1. Background",
                "chapter": "Intro",
                "section": "1. Background",
                "subsection": "1.2 Details",   # when present
                "level": 2,                     # number of crumb components
                "first_chunk_id": 42,
                "first_chunk_seq": 3,
                "chunk_ids": [42, 43, 44],
            }
        """
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            doc_id = self._resolve_doc_id(doc_id_or_path)
            doc_row = db.get_document_record_by_id(self.conn, doc_id)
            if not doc_row:
                raise SafeStoreError(f"Document '{doc_id_or_path}' not found.")

            path_bytes = doc_row[1]
            file_path = path_bytes.decode("utf-8", errors="ignore") if path_bytes else ""

            title: Optional[str] = None
            authors: Optional[str] = None
            abstract: Optional[str] = None

            outline_by_path: Dict[str, Dict[str, Any]] = {}
            ordered_paths: List[str] = []
            chunk_count = 0

            for chunk in self._iter_document_chunks(doc_id, decrypt=False):
                chunk_count += 1
                meta = chunk["metadata"]
                if not meta:
                    continue
                if title is None and meta.get("title"):
                    title = meta["title"]
                if authors is None and meta.get("authors"):
                    authors = meta["authors"]
                if abstract is None and meta.get("abstract"):
                    abstract = meta["abstract"]

                crumb_path = meta.get("path")
                if not crumb_path:
                    continue

                if crumb_path not in outline_by_path:
                    crumb_parts = [p.strip() for p in crumb_path.split(" / ") if p.strip()]
                    entry: Dict[str, Any] = {
                        "path": crumb_path,
                        "chapter": meta.get("chapter"),
                        "section": meta.get("section"),
                        "subsection": meta.get("subsection"),
                        "level": len(crumb_parts),
                        "first_chunk_id": chunk["chunk_id"],
                        "first_chunk_seq": chunk["chunk_seq"],
                        "chunk_ids": [chunk["chunk_id"]],
                    }
                    # Trim None-valued keys except path/level/chunk bookkeeping.
                    for k in ("chapter", "section", "subsection"):
                        if entry[k] is None:
                            entry.pop(k, None)
                    outline_by_path[crumb_path] = entry
                    ordered_paths.append(crumb_path)
                else:
                    outline_by_path[crumb_path]["chunk_ids"].append(chunk["chunk_id"])

            outline = [outline_by_path[p] for p in ordered_paths]
            mode_available = bool(outline)

            return {
                "doc_id": doc_id,
                "file_path": file_path,
                "title": title,
                "authors": authors,
                "abstract": abstract,
                "outline": outline,
                "chunk_count": chunk_count,
                "mode_available": mode_available,
                "note": (
                    None
                    if mode_available
                    else "Structural breadcrumbs require DocMetadataMode.PARSED; "
                         "re-index the document with metadata_mode='parsed' to "
                         "populate the outline."
                ),
            }

    def get_section_by_address(
        self,
        doc_id_or_path: Union[int, str, Path],
        address: Union[str, List[str], Dict[str, str]],
        *,
        match: Literal["exact", "prefix", "contains", "regex"] = "exact"
    ) -> Dict[str, Any]:
        """
        Resolve a chapter/section/subsection ADDRESS to its concatenated content.

        Requires PARSED-mode indexing (``metadata_mode="parsed"``) so that chunks
        carry ``path`` / ``chapter`` / ``section`` / ``subsection`` breadcrumbs.

        Parameters
        ----------
        doc_id_or_path : int | str | Path
        address : str | List[str] | Dict[str, str]
            - A full breadcrumb string ``"Intro / 1. Background"``.
            - A crumb list ``["Intro", "1. Background"]``.
            - A dict of ``{"chapter": "...", "section": "...", "subsection": "..."}``.
            - A single heading name matched as a path suffix at any depth.
        match : {"exact", "prefix", "contains", "regex"}
            Match strategy applied to the chunk ``path``. ``exact`` also
            accepts a bare heading that equals any breadcrumb component.

        Returns
        -------
        dict with keys ``doc_id``, ``file_path``, ``address``, ``resolved_path``,
        ``matched_chunks`` (list of ``{"chunk_id", "chunk_seq"}``), ``content``,
        ``found``. When no chunk matches, ``found`` is False and ``content`` is "".
        """
        if match not in ("exact", "prefix", "contains", "regex"):
            raise SafeStoreError(
                f"Invalid match mode '{match}'. Use 'exact', 'prefix', 'contains', or 'regex'."
            )

        import re as _re

        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            doc_id = self._resolve_doc_id(doc_id_or_path)
            doc_row = db.get_document_record_by_id(self.conn, doc_id)
            if not doc_row:
                raise SafeStoreError(f"Document '{doc_id_or_path}' not found.")
            path_bytes = doc_row[1]
            file_path = path_bytes.decode("utf-8", errors="ignore") if path_bytes else ""

            # Normalize the address into either a dict of fields or a path string.
            field_filter: Dict[str, str] = {}
            path_query: Optional[str] = None
            regex_obj = None

            if isinstance(address, dict):
                field_filter = {
                    k: str(v).strip()
                    for k, v in address.items()
                    if k in ("chapter", "section", "subsection") and v is not None and str(v).strip()
                }
                if not field_filter:
                    raise SafeStoreError(
                        "Address dict must contain at least one of: "
                        "chapter, section, subsection."
                    )
            elif isinstance(address, (list, tuple)):
                crumb = [str(p).strip() for p in address if str(p).strip()]
                if not crumb:
                    raise SafeStoreError("Address crumb list is empty.")
                path_query = " / ".join(crumb)
            elif isinstance(address, str):
                stripped = address.strip()
                if not stripped:
                    raise SafeStoreError("Address string is empty.")
                if " / " in stripped:
                    path_query = " / ".join(p.strip() for p in stripped.split(" / ") if p.strip())
                else:
                    path_query = stripped
            else:
                raise SafeStoreError(f"Unsupported address type: {type(address).__name__}.")

            if match == "regex" and path_query is not None:
                try:
                    regex_obj = _re.compile(path_query)
                except _re.error as e:
                    raise SafeStoreError(f"Invalid regex address: {e}") from e

            matched_chunks: List[Dict[str, Any]] = []
            parts: List[str] = []
            resolved_path: Optional[str] = None

            def _path_matches(chunk_meta: Dict[str, Any]) -> bool:
                crumb_path = chunk_meta.get("path")
                if field_filter:
                    return all(
                        str(chunk_meta.get(k, "")).strip() == v
                        for k, v in field_filter.items()
                    )
                if path_query is None:
                    return False
                if regex_obj is not None:
                    return bool(crumb_path and regex_obj.search(crumb_path))
                if match == "exact":
                    if crumb_path == path_query:
                        return True
                    # Single-heading exact: match any crumb component.
                    if crumb_path and " / " not in path_query:
                        return path_query in [p.strip() for p in crumb_path.split(" / ")]
                    return False
                if match == "prefix":
                    return bool(crumb_path and crumb_path.startswith(path_query))
                if match == "contains":
                    return bool(crumb_path and path_query in crumb_path)
                return False

            for chunk in self._iter_document_chunks(doc_id, decrypt=True):
                meta = chunk["metadata"]
                if not meta:
                    continue
                if not _path_matches(meta):
                    continue
                matched_chunks.append({
                    "chunk_id": chunk["chunk_id"],
                    "chunk_seq": chunk["chunk_seq"],
                })
                parts.append(chunk["text"])
                if resolved_path is None:
                    resolved_path = meta.get("path")

            return {
                "doc_id": doc_id,
                "file_path": file_path,
                "address": address,
                "resolved_path": resolved_path,
                "matched_chunks": matched_chunks,
                "content": "\n".join(parts),
                "found": bool(matched_chunks),
            }

    def get_document_subtree(
        self,
        doc_id_or_path: Union[int, str, Path],
        path_prefix: str
    ) -> Dict[str, Any]:
        """
        Return everything under a breadcrumb prefix, e.g.
        ``get_document_subtree("doc.md", "Intro / 1. Background")`` returns the
        outline of sections under that prefix plus their concatenated content.

        Requires PARSED-mode indexing (``metadata_mode="parsed"``).

        Returns
        -------
        dict with keys ``doc_id``, ``file_path``, ``path_prefix``,
        ``sections`` (outline-style entries under the prefix) and ``content``.
        """
        with self._instance_lock:
            self._ensure_connection()
            assert self.conn is not None

            doc_id = self._resolve_doc_id(doc_id_or_path)
            doc_row = db.get_document_record_by_id(self.conn, doc_id)
            if not doc_row:
                raise SafeStoreError(f"Document '{doc_id_or_path}' not found.")
            path_bytes = doc_row[1]
            file_path = path_bytes.decode("utf-8", errors="ignore") if path_bytes else ""

            prefix = " / ".join(p.strip() for p in str(path_prefix).split(" / ") if p.strip())
            if not prefix:
                raise SafeStoreError("path_prefix must be a non-empty breadcrumb string.")

            sections_by_path: Dict[str, Dict[str, Any]] = {}
            ordered_paths: List[str] = []
            parts: List[str] = []

            for chunk in self._iter_document_chunks(doc_id, decrypt=True):
                meta = chunk["metadata"]
                if not meta:
                    continue
                crumb_path = meta.get("path")
                if not crumb_path or not crumb_path.startswith(prefix):
                    continue

                parts.append(chunk["text"])

                if crumb_path not in sections_by_path:
                    crumb_parts = [p.strip() for p in crumb_path.split(" / ") if p.strip()]
                    entry: Dict[str, Any] = {
                        "path": crumb_path,
                        "chapter": meta.get("chapter"),
                        "section": meta.get("section"),
                        "subsection": meta.get("subsection"),
                        "level": len(crumb_parts),
                        "first_chunk_id": chunk["chunk_id"],
                        "first_chunk_seq": chunk["chunk_seq"],
                        "chunk_ids": [chunk["chunk_id"]],
                    }
                    for k in ("chapter", "section", "subsection"):
                        if entry[k] is None:
                            entry.pop(k, None)
                    sections_by_path[crumb_path] = entry
                    ordered_paths.append(crumb_path)
                else:
                    sections_by_path[crumb_path]["chunk_ids"].append(chunk["chunk_id"])

            return {
                "doc_id": doc_id,
                "file_path": file_path,
                "path_prefix": prefix,
                "sections": [sections_by_path[p] for p in ordered_paths],
                "content": "\n".join(parts),
            }

    def get_chunk_by_id(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        with self._instance_lock, self._optional_file_lock_context(f"get_chunk_by_id: {chunk_id}"):
            self._ensure_connection()
            assert self.conn is not None
            
            row = db.get_chunk_raw_details_by_id(self.conn, chunk_id)
            if not row: return None

            _, chunk_text_data, chunk_is_enc, path_bytes, doc_meta_data, doc_is_enc = row

            chunk_text: str
            if chunk_is_enc:
                if self.encryptor.is_enabled:
                    try: chunk_text = self.encryptor.decrypt(chunk_text_data)
                    except EncryptionError: chunk_text = "[Encrypted Chunk - Decryption Failed]"
                else: chunk_text = "[Encrypted Chunk - Key Unavailable]"
            else:
                chunk_text = chunk_text_data.decode('utf-8')

            meta_dict = None
            if doc_meta_data:
                if doc_is_enc:
                    if self.encryptor.is_enabled:
                        try: meta_dict = json.loads(self.encryptor.decrypt(doc_meta_data))
                        except (EncryptionError, json.JSONDecodeError): meta_dict = {"error": "Failed to decrypt or parse metadata"}
                    else: meta_dict = {"error": "Encrypted metadata but key unavailable"}
                else:
                    try: meta_dict = json.loads(doc_meta_data.decode('utf-8'))
                    except json.JSONDecodeError: meta_dict = {"error": "Failed to parse metadata"}

            return {
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "file_path": path_bytes.decode('utf-8'),
                "document_metadata": meta_dict
            }

    def get_datalake_view(
        self,
        method: Literal['umap', 'pca', 'tsne', 'incremental_pca'] = 'umap',
        n_components: int = 2,
        use_cache: bool = True,
        sample_size: Optional[int] = None,
        filter_doc_ids: Optional[List[int]] = None,
        output_format: Literal['dict', 'json_str', 'csv', 'dataframe'] = 'dict',
        include_chunk_text: bool = True,
        **kwargs
    ) -> Union[List[Dict[str, Any]], str, Any]:
        """
        Retrieves a 2D or 3D datalake semantic projection using UMAP, PCA, or t-SNE.
        Supports instant cached retrieval, sampling, and filtering.
        """
        with self._instance_lock:
            self._ensure_connection()
            return self.datalake.get_datalake_view(
                method=method,
                n_components=n_components,
                use_cache=use_cache,
                sample_size=sample_size,
                filter_doc_ids=filter_doc_ids,
                output_format=output_format,
                include_chunk_text=include_chunk_text,
                **kwargs
            )

    def stream_datalake_chunks(
        self,
        batch_size: int = 500,
        method: Literal['pca', 'incremental_pca'] = 'incremental_pca',
        n_components: int = 2
    ):
        """Streams datalake points in incremental batches without loading full vector matrices into RAM."""
        with self._instance_lock:
            self._ensure_connection()
            return self.datalake.stream_datalake_chunks(
                batch_size=batch_size,
                method=method,
                n_components=n_components
            )

    def export_datalake_html(
        self,
        output_file: Union[str, Path] = "datalake_view.html",
        title: str = "SafeStore Semantic Datalake Explorer",
        method: Literal['umap', 'pca', 'tsne'] = 'umap',
        n_components: int = 2,
        sample_size: Optional[int] = None,
        **kwargs
    ) -> Path:
        """Exports a standalone, interactive HTML 2D/3D visualizer for the entire datalake."""
        with self._instance_lock:
            self._ensure_connection()
            return self.datalake.export_datalake_html(
                output_file=output_file,
                title=title,
                method=method,
                n_components=n_components,
                sample_size=sample_size,
                **kwargs
            )

    def export_point_cloud(
        self,
        output_format: Literal['json_str', 'dict', 'csv'] = 'json_str',
        method: Literal['umap', 'pca', 'tsne'] = 'umap',
        n_components: int = 2,
        use_cache: bool = True,
        **kwargs
    ) -> Union[str, List[Dict[str, Any]]]:
        """
        Exports a point-cloud projection of document chunks (backward-compatible and enhanced).
        """
        with self._instance_lock:
            self._ensure_connection()
            return self.datalake.get_datalake_view(
                method=method,
                n_components=n_components,
                use_cache=use_cache,
                output_format=output_format,
                **kwargs
            )