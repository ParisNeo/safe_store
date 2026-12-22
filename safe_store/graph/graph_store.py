from __future__ import annotations
import sqlite3
import threading
import json
import uuid
import re
import inspect
import time
from pathlib import Path
from typing import (
    Optional, Callable, Dict, List, Any, Tuple, TYPE_CHECKING,
    Set, Union, Literal, Protocol, runtime_checkable
)
from ascii_colors import ASCIIColors, trace_exception
from ..core import db
from ..core.exceptions import (
    DatabaseError, ConfigurationError, GraphDBError, GraphProcessingError, LLMCallbackError,
    GraphError, QueryError, NodeNotFoundError, RelationshipNotFoundError, SafeStoreError
)
from ..utils.json_parsing import robust_json_parser
from rdflib import URIRef, RDF, OWL
from ..vectorization.base import BaseVectorizer
from .sparql.engine import SparqlEngine
from .ontology.tbox import TBoxManager
from .ontology.reasoner import SemanticReasoner

if TYPE_CHECKING:
    from ..store import SafeStore
    from .cognitive_memory import CognitiveMemoryStore

# -----------------------------------------------------------------------------
# Standard LLM Generator Callable Specifications
# -----------------------------------------------------------------------------

@runtime_checkable
class LLMGeneratorProtocol(Protocol):
    """
    Standard protocol for user-provided LLM generation callables.
    
    Any custom function, method, or callable object adhering to this signature
    can be plugged into SafeStore to power knowledge graph extraction,
    SPARQL query synthesis, entity fusion, and natural language graph queries.
    """
    def __call__(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        **kwargs: Any
    ) -> str:
        ...

LLMCallable = Union[
    LLMGeneratorProtocol,
    Callable[[str], str],
    Callable[..., str]
]
# Legacy two-argument progress callback: (fraction, message).
ProgressCallback = Callable[[float, str], None]
# Richer progress callback that also receives a structured `details` dict.
# Either `cb(fraction, message, details)` or `cb(fraction, message, details=details)`
# is supported; the legacy two-argument form keeps working unchanged.
ProgressDetailsCallback = Callable[..., None]


def wrap_llm_callable(target: Optional[Union[LLMCallable, Any]]) -> Optional[Callable[..., str]]:
    """
    Adapts an arbitrary callable or client object into a robust, standardized LLM generator.

    Handles:
    - 4-argument signature: (prompt, system_prompt=..., json_mode=..., **kwargs)
    - 1-argument signature: (prompt) -> str (automatically prepends system_prompt)
    - Client objects with generate_code / generate_text / generate_structured_content
    - MagicMock instances configured for either client methods or direct invocation
    """
    if target is None:
        return None

    def _client_adapter(prompt: str, system_prompt: Optional[str] = None, json_mode: bool = False, **kwargs) -> str:
        full_p = f"System: {system_prompt}\n\n{prompt}" if system_prompt else prompt
        try:
            # 1. Try generate_code if json_mode or prompt asks for code/json
            if hasattr(target, "generate_code") and (json_mode or "json" in prompt.lower() or "sparql" in prompt.lower()):
                lang = "sparql" if "sparql" in prompt.lower() else "json"
                res = target.generate_code(full_p, language=lang, temperature=kwargs.get("temperature", 0.1))
                if isinstance(res, str) and res.strip():
                    return res
                if res is not None and not (hasattr(res, "_mock_return_value") and str(res).startswith("<MagicMock")):
                    return str(res)

            # 2. Try generate_text
            if hasattr(target, "generate_text"):
                res = target.generate_text(full_p, max_new_tokens=kwargs.get("max_tokens", 1024), temperature=kwargs.get("temperature", 0.1))
                if isinstance(res, str) and res.strip():
                    return res
                if res is not None and not (hasattr(res, "_mock_return_value") and str(res).startswith("<MagicMock")):
                    return str(res)

            # 3. Try general generate
            if hasattr(target, "generate"):
                res = target.generate(full_p)
                if isinstance(res, str) and res.strip():
                    return res
                if res is not None and not (hasattr(res, "_mock_return_value") and str(res).startswith("<MagicMock")):
                    return str(res)

            # 4. If callable directly (e.g. MagicMock(return_value=...), function, or lambda)
            if callable(target):
                res = target(full_p)
                if isinstance(res, str):
                    return res
                if res is not None:
                    return str(res)
        except Exception as e:
            ASCIIColors.warning(f"Client adapter generation error: {e}")
        return ""

    # Distinguish client-like objects
    has_client_methods = (
        ("generate_code" in dir(target) or hasattr(target, "generate_code")) or
        ("generate_text" in dir(target) or hasattr(target, "generate_text")) or
        ("generate_structured_content" in dir(target) or hasattr(target, "generate_structured_content"))
    )

    if has_client_methods:
        # Check if generate_code or generate_text was explicitly set with a return value (like a mock client)
        gen_code = getattr(target, "generate_code", None)
        if gen_code is not None and hasattr(gen_code, "_mock_return_value"):
            try:
                from unittest.mock import DEFAULT
                if gen_code._mock_return_value is not DEFAULT:
                    return _client_adapter
            except ImportError:
                pass
        if not callable(target):
            return _client_adapter

    if not callable(target):
        return None

    # Inspect parameter signature of callable
    try:
        sig = inspect.signature(target)
        params = sig.parameters
        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        param_names = set(params.keys())
        accepts_system_prompt = "system_prompt" in param_names or has_var_kwargs
        accepts_json_mode = "json_mode" in param_names or has_var_kwargs
    except (ValueError, TypeError):
        has_var_kwargs = True
        accepts_system_prompt = True
        accepts_json_mode = True

    def _universal_generator(
        prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        **kwargs: Any
    ) -> str:
        # If target has client methods, attempt them first
        if has_client_methods:
            adapted = _client_adapter(prompt, system_prompt=system_prompt, json_mode=json_mode, **kwargs)
            if adapted and str(adapted).strip():
                return adapted

        if has_var_kwargs or (accepts_system_prompt and accepts_json_mode):
            call_kwargs = dict(kwargs)
            if accepts_system_prompt:
                call_kwargs["system_prompt"] = system_prompt
            if accepts_json_mode:
                call_kwargs["json_mode"] = json_mode
            try:
                res = target(prompt, **call_kwargs)
                return str(res) if res is not None else ""
            except TypeError:
                pass

        full_text = f"{system_prompt}\n\n{prompt}" if system_prompt and system_prompt.strip() else prompt
        try:
            res = target(full_text)
            return str(res) if res is not None else ""
        except Exception as e:
            ASCIIColors.warning(f"Custom LLM callable invocation failed: {e}")
            return ""

    return _universal_generator


def load_prompt(file_name: str) -> str:
    """Loads a prompt template from the 'prompts' subdirectory."""
    path = Path(__file__).parent / "prompts" / f"{file_name}.md"
    return path.read_text(encoding='utf-8')


class GraphStore:
    """
    Manages a knowledge graph within a SafeStore database.
    Provides SPARQL 1.1 querying, graph building, entity fusion, and relational traversal.
    Powered by a tool-agnostic custom LLM generator callable or native LOLLMS client.
    """
    GRAPH_FEATURES_ENABLED_KEY = "graph_features_enabled"
    DEFAULT_GRAPH_EXTRACTION_PROMPT_TEMPLATE = load_prompt("graph_extraction_prompt")
    DEFAULT_GRAPH_EXTRACTION_WITH_ONTOLOGY_PROMPT_TEMPLATE = load_prompt("graph_extraction_prompt_with_ontology")
    DEFAULT_GRAPH_EXTRACTION_BATCH_PROMPT_TEMPLATE = load_prompt("graph_extraction_prompt_batch")
    DEFAULT_QUERY_PARSING_PROMPT_TEMPLATE = load_prompt("query_parsing_prompt")
    DEFAULT_ENTITY_FUSION_PROMPT_TEMPLATE = load_prompt("entity_fusion_prompt")
    DEFAULT_SPARQL_GENERATION_PROMPT_TEMPLATE = load_prompt("sparql_generation_prompt")

    # Class-level defaults for backward compatibility and resilient resolution
    graph_extraction_prompt_template: str = DEFAULT_GRAPH_EXTRACTION_PROMPT_TEMPLATE
    query_parsing_prompt_template: str = DEFAULT_QUERY_PARSING_PROMPT_TEMPLATE
    entity_fusion_prompt_template: str = DEFAULT_ENTITY_FUSION_PROMPT_TEMPLATE
    sparql_generation_prompt_template: str = DEFAULT_SPARQL_GENERATION_PROMPT_TEMPLATE

    def __init__(
        self,
        store: "SafeStore",
        llm_generator: Optional[LLMCallable] = None,
        llm_executor_callback: Optional[Callable[[str], str]] = None,
        lollms_client: Optional[Any] = None,
        ontology: Optional[Union[Dict[str, Any], str]] = None,
        graph_extraction_prompt_template: Optional[str] = None,
        query_parsing_prompt_template: Optional[str] = None,
        entity_fusion_prompt_template: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
    ):
        self.store = store
        self.ontology = ontology
        # Optional explicit override for the LLM context window size (tokens).
        # When None, the budget is auto-detected from the lollms_client if possible,
        # otherwise falls back to a conservative default.
        self.max_context_tokens = max_context_tokens

        # 1. Resolve custom LLM generator callable (prioritizing explicit parameter, then store inheritance)
        candidate_generator = llm_generator or llm_executor_callback
        if candidate_generator is None and hasattr(store, "llm_generator") and store.llm_generator is not None:
            candidate_generator = store.llm_generator

        # 2. Resolve lollms_client instance if provided
        self.lollms_client = lollms_client
        if self.lollms_client is None and hasattr(store, "lollms_client") and store.lollms_client is not None:
            self.lollms_client = store.lollms_client
        if self.lollms_client is None and candidate_generator is None:
            self.lollms_client = self._try_resolve_lollms_client()

        # 3. Build unified, tool-agnostic generator callable
        if candidate_generator is not None:
            self._llm_generator = wrap_llm_callable(candidate_generator)
        elif self.lollms_client is not None:
            self._llm_generator = wrap_llm_callable(self.lollms_client)
        else:
            self._llm_generator = lambda prompt, **kwargs: '{"nodes": [], "relationships": []}'

        self.graph_extraction_prompt_template = graph_extraction_prompt_template or self.DEFAULT_GRAPH_EXTRACTION_PROMPT_TEMPLATE
        self.graph_extraction_batch_prompt_template = self.DEFAULT_GRAPH_EXTRACTION_BATCH_PROMPT_TEMPLATE
        self.query_parsing_prompt_template = query_parsing_prompt_template or self.DEFAULT_QUERY_PARSING_PROMPT_TEMPLATE
        self.entity_fusion_prompt_template = entity_fusion_prompt_template or self.DEFAULT_ENTITY_FUSION_PROMPT_TEMPLATE
        self.sparql_generation_prompt_template = self.DEFAULT_SPARQL_GENERATION_PROMPT_TEMPLATE
        self._sparql_engine: Optional[SparqlEngine] = None
        self._cognitive_memory: Optional[CognitiveMemoryStore] = None
        self._tbox_manager: Optional[TBoxManager] = None
        # Per-build cache of node-embedding text -> vector. In rolling-batch
        # graph building the LLM frequently re-emits the same entities across
        # batches; this cache prevents re-embedding identical node texts and
        # collapses the remaining redundant model-server requests.
        self._node_embed_cache: Dict[str, Any] = {}

        ASCIIColors.info(f"Initializing GraphStore with shared SafeStore for database: {self.store.db_path}")
        self._initialize_graph_features()

    @property
    def tbox(self) -> TBoxManager:
        if self._tbox_manager is None:
            self._tbox_manager = TBoxManager(load_core=True)
            # Load stored ontology turtle from database if persisted
            saved_turtle = db.get_store_metadata(self.conn, "ontology_turtle")
            if saved_turtle:
                self._tbox_manager.load_ontology(saved_turtle, format="turtle")
            elif isinstance(self.ontology, str) and self.ontology.strip():
                self._tbox_manager.load_ontology(self.ontology, format="turtle")
        return self._tbox_manager

    def save_ontology_to_db(self) -> None:
        """Persists the complete active TBox ontology schema into SQLite store_metadata."""
        with self.store._instance_lock:
            turtle_str = self.tbox.serialize_ontology()
            db.set_store_metadata(self.conn, "ontology_turtle", turtle_str)
            ASCIIColors.success("TBox ontology schema saved permanently to database.")

    def apply_reasoning(self, materialize_to_db: bool = False) -> Dict[str, Any]:
        """
        Runs RDFS and OWL deductive reasoning across the active graph.
        Returns the count and details of newly inferred triples.
        If materialize_to_db is True, synchronizes inferred facts permanently into SQLite.
        """
        with self.store._instance_lock, self.store._optional_file_lock_context("apply_reasoning"):
            rdf_graph = self.sparql_engine._hydrate_rdf_graph()
            reasoner = SemanticReasoner(rdf_graph, tbox=self.tbox)
            inferred_count, inferred_triples = reasoner.run_inference()

            if materialize_to_db and inferred_count > 0:
                synced_nodes, synced_rels = self.sparql_engine._sync_graph_to_sqlite(rdf_graph)
                return {
                    "inferred_count": inferred_count,
                    "inferred_triples": inferred_triples,
                    "materialized": True,
                    "nodes_synchronized": synced_nodes,
                    "relationships_synchronized": synced_rels
                }

            return {
                "inferred_count": inferred_count,
                "inferred_triples": inferred_triples,
                "materialized": False
            }

    def check_consistency(self) -> Dict[str, Any]:
        """
        Validates the knowledge graph against exclusivity and disjointness constraints.
        Checks for mutually exclusive classes (owl:disjointWith), functional property violations,
        and contradictory assertions.
        """
        with self.store._instance_lock:
            rdf_graph = self.sparql_engine._hydrate_rdf_graph()
            reasoner = SemanticReasoner(rdf_graph, tbox=self.tbox)
            # Run inference first to expose latent contradictions
            reasoner.run_inference()
            return reasoner.check_consistency()

    @property
    def llm_executor(self) -> Callable[..., str]:
        return self._llm_generator

    @llm_executor.setter
    def llm_executor(self, value: Optional[Callable[..., str]]) -> None:
        self.set_llm_generator(value)

    @property
    def llm_generator(self) -> Callable[..., str]:
        return self._llm_generator

    @llm_generator.setter
    def llm_generator(self, value: Optional[Callable[..., str]]) -> None:
        self.set_llm_generator(value)

    def set_llm_generator(self, generator: LLMCallable) -> None:
        """
        Sets or updates the custom LLM generator callable.
        
        Accepts any callable matching:
            generator(prompt: str, system_prompt: Optional[str] = None, json_mode: bool = False, **kwargs) -> str
        or a simple single-argument callable:
            generator(prompt: str) -> str
        """
        self._llm_generator = wrap_llm_callable(generator) if generator is not None else (lambda prompt, **kwargs: '{"nodes": [], "relationships": []}')

    def set_llm_executor(self, executor: Callable[[str], str]) -> None:
        """Backward-compatible alias for set_llm_generator."""
        self.set_llm_generator(executor)

    def set_lollms_client(self, client: Any) -> None:
        """Sets or updates the active LollmsClient instance."""
        self.lollms_client = client
        if client is not None:
            self.set_llm_generator(client)

    @staticmethod
    def _try_resolve_lollms_client() -> Optional[Any]:
        """Softly attempts to resolve an active LollmsClient without creating a hard dependency."""
        try:
            from lollms_client.lollms_config_cli_env import get_client_from_env
            client = get_client_from_env()
            if client and getattr(client, "llm", None):
                ASCIIColors.info("GraphStore: Connected to active LOLLMS Client from environment.")
                return client
        except (ImportError, Exception):
            pass
        return None

    def has_structured_lollms_support(self) -> bool:
        """Returns True if an active LOLLMS client with structured generation is connected."""
        return self.lollms_client is not None and hasattr(self.lollms_client, "generate_structured_content")

    @property
    def memory(self) -> CognitiveMemoryStore:
        if self._cognitive_memory is None:
            from .cognitive_memory import CognitiveMemoryStore
            self._cognitive_memory = CognitiveMemoryStore(self)
        return self._cognitive_memory

    @property
    def conn(self) -> sqlite3.Connection:
        self.store._ensure_connection()
        assert self.store.conn is not None, "SafeStore connection is not available."
        return self.store.conn

    @property
    def encryptor(self):
        return self.store.encryptor

    @property
    def embedder(self) -> BaseVectorizer:
        """Directly uses the vectorizer from the parent SafeStore instance."""
        self.store._ensure_connection()
        if not hasattr(self.store, 'vectorizer') or self.store.vectorizer is None:
            raise ConfigurationError("The parent SafeStore has not been initialized with a vectorizer.")
        return self.store.vectorizer

    @property
    def sparql_engine(self) -> SparqlEngine:
        if self._sparql_engine is None or self._sparql_engine.conn != self.conn:
            self._sparql_engine = SparqlEngine(self.conn)
        return self._sparql_engine

    def _initialize_graph_features(self) -> None:
        with self.store._instance_lock, self.store._optional_file_lock_context("Graph feature initialization"):
            try:
                db.initialize_schema(self.conn)
                self.conn.execute("BEGIN")
                if db.get_store_metadata(self.conn, self.GRAPH_FEATURES_ENABLED_KEY) != "true":
                    db.set_store_metadata(self.conn, self.GRAPH_FEATURES_ENABLED_KEY, "true")

                embedder_instance = self.embedder
                if embedder_instance.dim is None:
                    vectorizer_name_for_error = self.store.vectorizer_name if hasattr(self.store, 'vectorizer_name') else 'unknown'
                    raise ConfigurationError(f"GraphStore embedder '{vectorizer_name_for_error}' has an unknown dimension.")
                db.enable_vector_search_on_graph_nodes(self.conn, embedder_instance.dim)
                self.conn.commit()
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise GraphError("Failed to initialize GraphStore features.") from e

    def _format_ontology_for_prompt(self) -> str:
        """Formats the ontology for the LLM prompt."""
        if isinstance(self.ontology, str) and self.ontology.strip():
            return self.ontology.strip()

        if isinstance(self.ontology, dict):
            lines = []
            nodes = self.ontology.get("nodes")
            if isinstance(nodes, dict) and nodes:
                lines.append("NODE LABELS and PROPERTIES:")
                for label, details in nodes.items():
                    details = details or {}
                    desc = details.get("description", "")
                    lines.append(f"  - {label}: {desc}")
                    properties = details.get("properties")
                    if isinstance(properties, dict):
                        for prop, prop_desc in properties.items():
                            lines.append(f"    - {prop}: {prop_desc}")

            relationships = self.ontology.get("relationships")
            if isinstance(relationships, dict) and relationships:
                if lines: lines.append("")
                lines.append("RELATIONSHIP TYPES and CONSTRAINTS:")
                for rel_type, details in relationships.items():
                    details = details or {}
                    desc = details.get("description", "")
                    source = details.get("source", "Any")
                    target = details.get("target", "Any")
                    lines.append(f"  - {rel_type} (Source: {source}, Target: {target}): {desc}")

            if lines:
                return "\n".join(lines)

        return "No specific ontology provided. Extract entities and relationships based on the text context."

    def _get_graph_extraction_prompt(self, chunk_text: str, guidance: Optional[str] = None) -> str:
        user_guidance = guidance if guidance and guidance.strip() else "Extract all relevant properties you can identify."
        has_valid_ontology = isinstance(self.ontology, (dict, str)) and self.ontology

        if has_valid_ontology:
            template = self.DEFAULT_GRAPH_EXTRACTION_WITH_ONTOLOGY_PROMPT_TEMPLATE
            ontology_schema = self._format_ontology_for_prompt()
            guidance_text = ("" if not ontology_schema else "Ontology:\n"+ontology_schema+"\nGuidance:\n") + user_guidance
            try:
                return template.format(chunk_text=chunk_text, user_guidance=guidance_text)
            except KeyError:
                return template.replace("{chunk_text}", chunk_text).replace("{user_guidance}", guidance_text)
        else:
            template = getattr(self, "graph_extraction_prompt_template", None) or self.DEFAULT_GRAPH_EXTRACTION_PROMPT_TEMPLATE
            try:
                return template.format(chunk_text=chunk_text, user_guidance=user_guidance)
            except KeyError:
                return template.replace("{chunk_text}", chunk_text).replace("{user_guidance}", user_guidance)

    def _get_query_parsing_prompt(self, natural_language_query: str) -> str:
        template = getattr(self, "query_parsing_prompt_template", None) or self.DEFAULT_QUERY_PARSING_PROMPT_TEMPLATE
        try:
            return template.format(natural_language_query=natural_language_query)
        except KeyError:
            return template.replace("{natural_language_query}", natural_language_query)

    def _get_entity_fusion_prompt(self, node_a_props: Dict, node_b_props: Dict, label: str) -> str:
        template = getattr(self, "entity_fusion_prompt_template", None) or self.DEFAULT_ENTITY_FUSION_PROMPT_TEMPLATE
        try:
            return template.format(
                node_a_properties=json.dumps(node_a_props, indent=2),
                node_b_properties=json.dumps(node_b_props, indent=2),
                entity_label=label
            )
        except KeyError:
            return (
                template
                .replace("{node_a_properties}", json.dumps(node_a_props, indent=2))
                .replace("{node_b_properties}", json.dumps(node_b_props, indent=2))
                .replace("{entity_label}", label)
            )

    def generate_sparql(self, natural_language_query: str, guidance: Optional[str] = None) -> str:
        """
        Translates a natural language question into an executable W3C SPARQL 1.1 query
        using the configured LLM callable, grounded in the database's live entity classes and schema.
        """
        info = self.get_graph_info()
        schema_lines = []
        if info.get("nodes_by_label"):
            schema_lines.append("Existing Entity Classes (Node Labels):")
            for lbl, count in info["nodes_by_label"].items():
                schema_lines.append(f"  - ont:{lbl} ({count} instances)")

        if info.get("relationships_by_type"):
            schema_lines.append("\nExisting Relationship Types (Object Properties):")
            for rtype, count in info["relationships_by_type"].items():
                schema_lines.append(f"  - ex:{rtype} / ont:{rtype} ({count} connections)")

        if info.get("ontology") and isinstance(info["ontology"], dict):
            schema_lines.append(f"\nOntology Summary: {json.dumps(info['ontology'])}")

        schema_context = "\n".join(schema_lines) if schema_lines else "General knowledge graph with nodes and directed relationships."

        template = getattr(self, "sparql_generation_prompt_template", None) or self.DEFAULT_SPARQL_GENERATION_PROMPT_TEMPLATE
        try:
            prompt = template.format(
                schema_context=schema_context + (f"\nAdditional Guidance: {guidance}" if guidance else ""),
                natural_language_query=natural_language_query.strip()
            )
        except KeyError:
            prompt = (
                template
                .replace("{schema_context}", schema_context + (f"\nAdditional Guidance: {guidance}" if guidance else ""))
                .replace("{natural_language_query}", natural_language_query.strip())
            )

        system_prompt = (
            "You are an expert semantic web engineer and W3C SPARQL 1.1 query generator. "
            "Translate the user question into an executable SPARQL 1.1 query matching the schema."
        )

        raw_response = self.llm_generator(
            prompt=prompt,
            system_prompt=system_prompt,
            json_mode=False
        )

        if not raw_response or not str(raw_response).strip():
            raise SafeStoreError("Failed to generate SPARQL query: LLM generator returned empty response.")

        cleaned = str(raw_response).strip()
        code_match = re.search(r'```(?:sparql|sql)?\s*([\s\S]*?)\s*```', cleaned, re.IGNORECASE)
        if code_match:
            cleaned = code_match.group(1).strip()

        if "PREFIX" not in cleaned.upper():
            prefixes = (
                "PREFIX ex: <http://example.org/>\n"
                "PREFIX ont: <http://example.org/ontology/>\n"
                "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n"
                "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
            )
            cleaned = prefixes + cleaned

        return cleaned

    def get_structured_extraction_schema(self) -> Dict[str, Any]:
        """
        Builds a W3C-compliant JSON Schema for structured generation,
        dynamically constrained by the ontology when provided.
        """
        node_label_schema: Dict[str, Any] = {
            "type": "string",
            "description": "The category or class of the entity (e.g. Person, Concept, Tool, Organization)"
        }
        rel_type_schema: Dict[str, Any] = {
            "type": "string",
            "description": "Uppercase relationship type (e.g. USES, PART_OF, CREATED_BY, RELATES_TO)"
        }

        if isinstance(self.ontology, dict):
            if "nodes" in self.ontology and self.ontology["nodes"]:
                node_label_schema["enum"] = list(self.ontology["nodes"].keys())
            if "relationships" in self.ontology and self.ontology["relationships"]:
                rel_type_schema["enum"] = list(self.ontology["relationships"].keys())

        return {
            "type": "object",
            "properties": {
                "nodes": {
                    "type": "array",
                    "description": "List of key entities, tools, concepts, organizations, or individuals.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": node_label_schema,
                            "properties": {
                                "type": "object",
                                "description": "Key-value attributes. Must include an identifying_value.",
                                "properties": {
                                    "identifying_value": {
                                        "type": "string",
                                        "description": "Canonical name or unique identifier of the entity"
                                    },
                                    "name": {"type": "string"},
                                    "description": {"type": "string"}
                                },
                                "required": ["identifying_value"]
                            }
                        },
                        "required": ["label", "properties"]
                    }
                },
                "relationships": {
                    "type": "array",
                    "description": "Directed connections between extracted nodes.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source_node_label": {"type": "string"},
                            "source_node_identifying_value": {"type": "string"},
                            "target_node_label": {"type": "string"},
                            "target_node_identifying_value": {"type": "string"},
                            "type": rel_type_schema,
                            "properties": {
                                "type": "object",
                                "description": "Optional attributes describing the relationship."
                            }
                        },
                        "required": [
                            "source_node_label",
                            "source_node_identifying_value",
                            "target_node_label",
                            "target_node_identifying_value",
                            "type"
                        ]
                    }
                }
            },
            "required": ["nodes", "relationships"]
        }

    def _sanitize_chunk_for_llm(self, text: Union[str, bytes]) -> str:
        """Sanitizes text chunk before sending to LLM, replacing inline base64 image blobs."""
        if isinstance(text, bytes):
            clean = text.decode('utf-8', errors='ignore')
        else:
            clean = str(text)

        clean = re.sub(r'!\[([^\]]*)\]\(data:image\/[^;]+;base64,[A-Za-z0-9+/=\s]+\)', r'[Image: \1]', clean)
        return clean

    # -------------------------------------------------------------------------
    # Document-level adaptive extraction helpers (context budgeting & rolling)
    # -------------------------------------------------------------------------

    DEFAULT_MAX_CONTEXT_TOKENS = 8192
    # Fraction of the model's context window we allow ourselves to consume by
    # the *input* of a single extraction call (leaves room for the response and
    # the prompt scaffolding). Documents whose text fits under this fraction are
    # ingested in one pass; larger ones are batch-processed with rolling context.
    CONTEXT_BUDGET_FRACTION = 0.6

    def _invoke_progress(
        self,
        callback: Optional[Callable[..., None]],
        fraction: float,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Invoke a progress callback, remaining backward-compatible with
        legacy `(fraction, message)` callbacks while enriching the ones
        that accept a third `details` argument.

        The structured `details` dict carries machine-readable status such as
        `phase`, `doc_name`, `doc_index`, `total_docs`, `batch_index`,
        `total_batches`, `running_nodes`, `running_relationships`, and
        `elapsed_seconds`, so caller apps (web UIs, servers) can render rich
        progress instead of parsing the message string.
        """
        if callback is None:
            return
        try:
            sig = inspect.signature(callback)
            params = sig.parameters
            accepts_details = (
                "details" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                or len(params) >= 3
            )
        except (TypeError, ValueError):
            accepts_details = False

        try:
            if accepts_details:
                try:
                    callback(float(fraction), message, details or {})
                except TypeError:
                    # Callback got a `details` kwarg only.
                    callback(float(fraction), message, details=details or {})
            else:
                callback(float(fraction), message)
        except Exception:
            # Never let a faulty progress callback crash the build.
            pass

    def _resolve_context_token_budget(self) -> int:
        """Return the effective token budget for a single LLM extraction call.

        Priority: explicit `max_context_tokens` override -> lollms_client.get_ctx_size()
        -> fallback to DEFAULT_MAX_CONTEXT_TOKENS.
        """
        explicit = getattr(self, "max_context_tokens", None)
        if explicit and explicit > 0:
            return int(explicit)

        client = getattr(self, "lollms_client", None)
        if client is not None:
            try:
                getter = getattr(client, "get_ctx_size", None)
                if callable(getter):
                    ctx = getter()
                    if ctx and int(ctx) > 0:
                        return int(ctx)
            except Exception:
                pass
            # Some lollms_client-like objects expose the value as an attribute.
            for attr in ("ctx_size", "context_size", "n_ctx"):
                try:
                    val = getattr(client, attr, None)
                    if val and int(val) > 0:
                        return int(val)
                except Exception:
                    continue
        return self.DEFAULT_MAX_CONTEXT_TOKENS

    def _count_tokens(self, text: str) -> int:
        """Best-effort token counter using the store's chunkizer tokenizer.

        Falls back to a cheap ~4-chars-per-token heuristic when no tokenizer is
        available. Never raises.
        """
        if not text:
            return 0
        tokenizer = None
        try:
            tokenizer = getattr(self.store, "tokenizer_for_chunking", None)
            if tokenizer is None and hasattr(self.store, "_ensure_chunking_tokenizer"):
                tokenizer = self.store._ensure_chunking_tokenizer()
        except Exception:
            tokenizer = None
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text))
            except Exception:
                pass
        # Heuristic: ~4 characters per token is a safe average for natural text.
        return max(1, len(text) // 4)

    def _split_text_to_token_limit(self, text: str, token_limit: int) -> List[str]:
        """Split `text` into consecutive slices each at most ~`token_limit` tokens.

        The splitter prefers natural boundaries (paragraph -> sentence -> hard
        slice) and never loses content: joining the slices reproduces the text's
        semantic coverage without dropping characters. `token_limit` is clamped to
        a sane minimum so we never emit 1-token slices.
        """
        if not text:
            return []
        limit = max(256, int(token_limit))
        if self._count_tokens(text) <= limit:
            return [text]

        # First split on paragraph boundaries. Group paragraphs until the limit
        # is reached; any single paragraph larger than `limit` is then split
        # further on sentence boundaries, then on hard character slicing.
        paragraphs = re.split(r'\n\s*\n', text)
        batches: List[str] = []
        current: List[str] = []
        current_len = 0

        def _flush():
            nonlocal current, current_len
            if current:
                batches.append("\n\n".join(current))
                current = []
                current_len = 0

        for para in paragraphs:
            if not para:
                continue
            p_tokens = self._count_tokens(para)
            if p_tokens > limit:
                _flush()
                batches.extend(self._split_text_hard(para, limit))
                continue
            if current_len + p_tokens > limit and current:
                _flush()
            current.append(para)
            current_len += p_tokens
        _flush()
        return batches if batches else [text]

    def _split_text_hard(self, text: str, token_limit: int) -> List[str]:
        """Split an oversized chunk on sentence boundaries, then on character count."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        batches: List[str] = []
        current = ""
        for sent in sentences:
            candidate = (current + " " + sent).strip() if current else sent
            if self._count_tokens(candidate) <= token_limit:
                current = candidate
            else:
                if current:
                    batches.append(current)
                if self._count_tokens(sent) <= token_limit:
                    current = sent
                else:
                    # A single "sentence" is itself too large: hard-slice by
                    # character budget (approx 4 chars/token, with safety margin).
                    char_budget = max(200, token_limit * 3)
                    for i in range(0, len(sent), char_budget):
                        piece = sent[i:i + char_budget]
                        if self._count_tokens(piece) > token_limit and len(piece) > 200:
                            # Recursive safeguard with a smaller budget.
                            batches.extend(self._split_text_hard(piece, max(64, token_limit // 2)))
                        else:
                            batches.append(piece)
                    current = ""
        if current:
            batches.append(current)
        return batches

    def _format_prior_triplets_for_prompt(self, prior_triplets: Dict[str, Any]) -> str:
        """Render the rolling context (triplets already extracted in this document)
        into a compact, LLM-readable summary suitable for inclusion in the next
        batch's extraction prompt."""
        if not prior_triplets:
            return "(none — this is the first batch)"
        nodes = prior_triplets.get("nodes") or []
        rels = prior_triplets.get("relationships") or []
        if not nodes and not rels:
            return "(none — this is the first batch)"

        lines: List[str] = []
        # Only include the identifying info + a couple of key props per node so
        # the context stays small; the LLM only needs to recognise already-known
        # entities and avoid re-creating them with different identifiers.
        if nodes:
            lines.append("Known nodes (label | identifying_value | distinguishing_properties):")
            for n in nodes[:400]:
                label = n.get("label", "?")
                props = n.get("properties") or {}
                id_val = props.get("identifying_value", "")
                other = {k: v for k, v in props.items()
                         if k != "identifying_value" and not isinstance(v, (list, dict))}
                # Truncate prop values for compactness.
                snippet_parts = []
                for k, v in list(other.items())[:4]:
                    s = str(v)
                    if len(s) > 60:
                        s = s[:57] + "..."
                    snippet_parts.append(f"{k}={s}")
                snippet = "; ".join(snippet_parts)
                lines.append(f"  - {label} | {id_val} | {snippet}".rstrip(" |"))
        if rels:
            lines.append("Known relationships (source -> type -> target):")
            for r in rels[:600]:
                lines.append(
                    f"  - ({r.get('source_node_label','?')}: {r.get('source_node_identifying_value','')}) "
                    f"--[{r.get('type','?')}]--> "
                    f"({r.get('target_node_label','?')}: {r.get('target_node_identifying_value','')})"
                )
        return "\n".join(lines)

    def _get_batch_extraction_prompt(
        self,
        chunk_text: str,
        prior_triplets: Dict[str, Any],
        guidance: Optional[str] = None,
    ) -> str:
        """Build the extraction prompt for one batch when a rolling context is in
        play (document was split because it exceeded the context budget)."""
        user_guidance = guidance if guidance and guidance.strip() else "Extract all relevant properties you can identify."
        ontology_schema = self._format_ontology_for_prompt()
        ontology_prefix = "" if not ontology_schema else "\nOntology:\n" + ontology_schema
        guidance_text = ontology_prefix + "\nGuidance:\n" + user_guidance

        template = getattr(
            self,
            "graph_extraction_batch_prompt_template",
            None
        ) or self.DEFAULT_GRAPH_EXTRACTION_BATCH_PROMPT_TEMPLATE

        prior_summary = self._format_prior_triplets_for_prompt(prior_triplets)
        try:
            return template.format(
                chunk_text=chunk_text,
                user_guidance=guidance_text,
                prior_triplets=prior_summary,
            )
        except KeyError:
            return (
                template
                .replace("{chunk_text}", chunk_text)
                .replace("{user_guidance}", guidance_text)
                .replace("{prior_triplets}", prior_summary)
            )

    def _call_extraction_llm(self, prompt: str, source_label: str) -> Optional[Dict[str, Any]]:
        """Invoke the configured LLM for a single extraction prompt and return the
        parsed JSON dict, or None on failure."""
        system_prompt = (
            "You are an expert knowledge graph extraction engine. "
            "Extract all entities (nodes), their attributes, and directed relationships (triplets) "
            "from the document content, strictly conforming to the requested JSON format."
        )
        try:
            raw_response = self.llm_generator(
                prompt=prompt,
                system_prompt=system_prompt,
                json_mode=True
            )
        except Exception as e:
            ASCIIColors.warning(f"LLM extraction call failed for {source_label}: {e}")
            return None
        if not raw_response:
            ASCIIColors.warning(f"LLM extraction returned empty response for {source_label}.")
            return None
        try:
            return robust_json_parser(raw_response)
        except Exception as e:
            ASCIIColors.warning(
                f"Failed to parse LLM extraction response for {source_label}: {e}\n"
                f"Raw Response preview: {str(raw_response)[:200]}"
            )
            return None

    def _normalize_triplets(self, parsed: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Normalize a parsed extraction into a canonical `{nodes, relationships}` dict."""
        if not isinstance(parsed, dict):
            return {"nodes": [], "relationships": []}
        nodes = [n for n in parsed.get("nodes", [])
                 if isinstance(n, dict) and "label" in n and isinstance(n.get("properties"), dict)]
        rels = [r for r in parsed.get("relationships", []) if isinstance(r, dict)]
        return {"nodes": nodes, "relationships": rels}

    def _extract_triplets(
        self,
        text: str,
        guidance: Optional[str] = None,
        source_label: str = "text",
        prior_triplets: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Pure customer-facing extraction: returns normalized `{nodes, relationships}`
        without touching the database. Supports both the single-shot path (when
        `prior_triplets` is None) and the rolling-batch path (when a rolling state
        dict is provided)."""
        sanitized_text = self._sanitize_chunk_for_llm(text)
        if not sanitized_text.strip():
            return {"nodes": [], "relationships": []}

        # Priority 1: LOLLMS structured content generation when no rolling state is needed.
        if prior_triplets is None and self.lollms_client is not None and hasattr(self.lollms_client, "generate_structured_content"):
            try:
                schema = self.get_structured_extraction_schema()
                ontology_context = self._format_ontology_for_prompt()
                system_prompt = (
                    "You are an expert knowledge graph extraction engine. "
                    "Extract all entities (nodes), their attributes, and directed relationships (triplets) "
                    "from the document content, strictly conforming to the schema.\n\n"
                    f"Ontology Schema / Constraints:\n{ontology_context}\n\n"
                    f"Document Content:\n{sanitized_text}"
                )
                user_prompt = "Create a complete, rich knowledge graph representation of the text as structured triplets."
                if guidance:
                    user_prompt += f" Guidance: {guidance}"
                structured = self.lollms_client.generate_structured_content(
                    system_prompt=system_prompt,
                    prompt=user_prompt,
                    schema=schema
                )
                if isinstance(structured, dict):
                    return self._normalize_triplets(structured)
                if isinstance(structured, str):
                    return self._normalize_triplets(robust_json_parser(structured))
            except Exception as e:
                ASCIIColors.warning(f"Structured content generation fallback for {source_label}: {e}")

        # Priority 2: generic LLM callable path.
        if prior_triplets is not None:
            prompt = self._get_batch_extraction_prompt(sanitized_text, prior_triplets, guidance)
        else:
            prompt = self._get_graph_extraction_prompt(sanitized_text, guidance)
        return self._normalize_triplets(self._call_extraction_llm(prompt, source_label))

    def _fuse_triplets_into_graph(
        self,
        triplets: Dict[str, Any],
        chunk_ids: List[int],
        source_label: str = "text",
    ) -> Tuple[int, int, int]:
        """Fuse a normalized triplet set into the graph.

        Performs node-level entity resolution via `_fuse_or_create_node`, links
        every node to the source chunks for provenance, and creates relationships
        while deduplicating identical (source, type, target) edges.

        Returns (nodes_created, rels_created, nodes_linked).
        """
        nodes_data = triplets.get("nodes", []) if isinstance(triplets, dict) else []
        rels_data = triplets.get("relationships", []) if isinstance(triplets, dict) else []

        # Map within-batch identifiers to canonical graph node ids. Note we key
        # by the RAW identifying value the LLM emitted in THIS batch, so that
        # relationships referencing that batch-local id resolve to the correct
        # graph node — even after entity fusion may have merged it into an
        # existing graph node (potentially disambiguated from a same-named one).
        node_map: Dict[Tuple[str, str], int] = {}
        nodes_created = 0
        rels_created = 0
        nodes_linked = 0

        # --- Filter valid nodes and pre-compute ONE batched embedding for all of
        #     them. This replaces the previous per-node `embedder.vectorize([...])`
        #     call (which produced one model-server request per node and caused
        #     the "1 text chunks ... Inferred 1 embeddings" request flood). ---
        valid_nodes: List[Tuple[str, Dict[str, Any]]] = []
        for n in nodes_data:
            if not isinstance(n, dict) or "label" not in n or "properties" not in n:
                continue
            props = n["properties"]
            if not isinstance(props, dict):
                continue
            valid_nodes.append((str(n["label"]), props))

        # Embed each node exactly once (using the same text shape the fusion
        # search uses) in a few batched requests instead of N single requests.
        _BATCH_SEARCH_EMBED_SIZE = 32
        try:
            search_texts = [
                f"An entity of type {lbl} with properties {json.dumps(props)}."
                for lbl, props in valid_nodes
            ]
            node_search_vectors = self._vectorize_texts_batched(
                search_texts, batch_size=_BATCH_SEARCH_EMBED_SIZE
            )
        except Exception as e:
            ASCIIColors.warning(
                f"Batched node embedding failed for {source_label}, falling back to per-node embedding: {e}"
            )
            node_search_vectors = [None] * len(valid_nodes)

        for idx, (label, props) in enumerate(valid_nodes):
            precomputed_vec = node_search_vectors[idx] if idx < len(node_search_vectors) else None

            node_id = self._fuse_or_create_node(label, props, query_vector=precomputed_vec)

            # Store the node's search vector (reuse the precomputed one → no new
            # model-server call). Falls back to a per-node embed only when the
            # batched call failed.
            if precomputed_vec is not None:
                try:
                    db.update_node_vector(self.conn, node_id, precomputed_vec)
                except Exception as e:
                    ASCIIColors.warning(f"Could not store vector for node {node_id}: {e}")
            else:
                self._vectorize_and_store_node_update(node_id, label, props)

            for cid in chunk_ids:
                db.link_node_to_chunk(self.conn, node_id, cid)
                nodes_linked += 1

            id_key, id_val = self._get_node_identifying_parts(props)
            if id_val:
                node_map[(label.lower(), str(id_val).strip().lower())] = node_id
                node_map[(label, str(id_val))] = node_id
            nodes_created += 1

        for r in rels_data:
            src_label = str(r.get("source_node_label", ""))
            src_val = str(r.get("source_node_identifying_value", ""))
            tgt_label = str(r.get("target_node_label", ""))
            tgt_val = str(r.get("target_node_identifying_value", ""))
            rel_type = str(r.get("type", ""))

            src_id = node_map.get((src_label.lower(), src_val.strip().lower())) or node_map.get((src_label, src_val))
            if not src_id and src_label and src_val:
                src_id = db.get_graph_node_by_signature(self.conn, f"{src_label}:{src_val.strip().lower()}")

            tgt_id = node_map.get((tgt_label.lower(), tgt_val.strip().lower())) or node_map.get((tgt_label, tgt_val))
            if not tgt_id and tgt_label and tgt_val:
                tgt_id = db.get_graph_node_by_signature(self.conn, f"{tgt_label}:{tgt_val.strip().lower()}")

            if src_id and tgt_id and rel_type:
                if self._relationship_exists(src_id, tgt_id, rel_type):
                    # Skip duplicate edges to keep the graph clean across batches.
                    continue
                props = r.get("properties", {})
                props_json = json.dumps(props if isinstance(props, dict) else {})
                db.add_graph_relationship(self.conn, src_id, tgt_id, rel_type, props_json)
                rels_created += 1

        if nodes_created > 0 or rels_created > 0:
            ASCIIColors.info(
                f"{source_label}: Extracted {nodes_created} node(s) and {rels_created} relationship(s)."
            )
        return nodes_created, rels_created, nodes_linked

    def _relationship_exists(self, source_id: int, target_id: int, rel_type: str) -> bool:
        """Return True if an identical (source, type, target) edge already exists."""
        try:
            cursor = self.conn.execute(
                "SELECT 1 FROM graph_relationships WHERE source_node_id = ? "
                "AND target_node_id = ? AND relationship_type = ? LIMIT 1",
                (source_id, target_id, rel_type)
            )
            return cursor.fetchone() is not None
        except sqlite3.Error:
            return False

    def _merge_triplets(self, accumulator: Dict[str, Any], new_triplets: Dict[str, Any]) -> None:
        """Merge newly extracted triplets into the running accumulator in place.

        We keep a de-duplicated SEQUENCE-LEVEL record of what was extracted so
        the rolling-context prompt can show the LLM everything already known
        about this document. Duplicates are folded by (label, identifying_value)
        for nodes and (source, type, target) for relationships.
        """
        acc_nodes = accumulator.setdefault("nodes", [])
        acc_rels = accumulator.setdefault("relationships", [])

        # Index existing accumulator nodes by (label, id_val.lower()).
        def _node_key(node: Dict[str, Any]) -> Tuple[str, str]:
            props = node.get("properties") or {}
            id_val = str(props.get("identifying_value", "")).strip().lower()
            return (str(node.get("label", "")).lower(), id_val)

        existing_node_idx: Dict[Tuple[str, str], int] = {
            _node_key(n): i for i, n in enumerate(acc_nodes)
        }
        for n in new_triplets.get("nodes", []):
            key = _node_key(n)
            if key in existing_node_idx:
                # Merge non-destructive properties into existing accumulator entry.
                base = acc_nodes[existing_node_idx[key]]
                base_props = base.setdefault("properties", {})
                for k, v in (n.get("properties") or {}).items():
                    if k not in base_props or not base_props[k]:
                        base_props[k] = v
            else:
                existing_node_idx[key] = len(acc_nodes)
                acc_nodes.append(n)

        def _rel_key(rel: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
            return (
                str(rel.get("source_node_label", "")).lower(),
                str(rel.get("source_node_identifying_value", "")).strip().lower(),
                str(rel.get("type", "")).lower(),
                str(rel.get("target_node_label", "")).lower(),
                str(rel.get("target_node_identifying_value", "")).strip().lower(),
            )

        existing_rel_keys: Set[Tuple[str, str, str, str, str]] = {_rel_key(r) for r in acc_rels}
        for r in new_triplets.get("relationships", []):
            key = _rel_key(r)
            if key not in existing_rel_keys:
                existing_rel_keys.add(key)
                acc_rels.append(r)

    def _extract_and_insert_graph(
        self,
        text: str,
        chunk_ids: List[int],
        guidance: Optional[str] = None,
        source_label: str = "text"
    ) -> Tuple[int, int]:
        """
        Extracts graph elements from a single text slice (whole doc or one batch)
        and links all extracted nodes to the provided chunk IDs for provenance.
        """
        triplets = self._extract_triplets(text, guidance=guidance, source_label=source_label)
        nodes_created, rels_created, _ = self._fuse_triplets_into_graph(
            triplets, chunk_ids, source_label=source_label
        )
        return nodes_created, rels_created

    def _extract_and_insert_graph_for_chunk(self, chunk_id: int, chunk_text: str, guidance: Optional[str] = None) -> Tuple[int, int]:
        """Legacy helper for single-chunk extraction."""
        return self._extract_and_insert_graph(
            text=chunk_text,
            chunk_ids=[chunk_id],
            guidance=guidance,
            source_label=f"Chunk #{chunk_id}"
        )

    def build_graph_for_document(
        self,
        doc_id: int,
        guidance: Optional[str] = None,
        mode: Literal['auto', 'document', 'batch_chunks', 'chunk'] = 'auto',
        chunks_per_batch: int = 5,
        progress_callback: Optional[ProgressCallback] = None,
        stop_event: Optional[threading.Event] = None,
        resume: bool = True
    ) -> Dict[str, Any]:
        """
        Builds graph nodes and relationships for a specific document with pause/resume support.

        Modes:
          - 'auto' (default): decides between single-pass and rolling-batch
            ingestion automatically based on the document size relative to the
            model's usable context window. If the document text fits in 60% of
            the context budget it is processed in one go; otherwise it is split
            into token-bounded batches processed sequentially, with the ontology
            PLUS the previously extracted triplets passed as rolling reference
            until the whole document is consumed.
          - 'document': force a single pass over the whole document.
          - 'batch_chunks': chunk-count-driven fixed batches (legacy behavior).
          - 'chunk': one chunk per LLM call (legacy behavior).
        """
        if stop_event and stop_event.is_set():
            return {"nodes_created": 0, "relationships_created": 0, "chunks_processed": 0, "stopped": True}

        with self.store._instance_lock, self.store._optional_file_lock_context(f"build_graph_for_document: {doc_id}"):
            # Fresh embedding cache for this document build so node embeddings are
            # reused across batches but never leak stale vectors across builds.
            self._node_embed_cache.clear()
            if resume:
                cursor = self.conn.execute(
                    "SELECT chunk_id, chunk_text, is_encrypted, chunk_seq FROM chunks WHERE doc_id = ? AND graph_processed_at IS NULL ORDER BY chunk_seq ASC",
                    (doc_id,)
                )
            else:
                cursor = self.conn.execute(
                    "SELECT chunk_id, chunk_text, is_encrypted, chunk_seq FROM chunks WHERE doc_id = ? ORDER BY chunk_seq ASC",
                    (doc_id,)
                )
            rows = cursor.fetchall()
            if not rows:
                return {"nodes_created": 0, "relationships_created": 0, "chunks_processed": 0, "already_processed": True}

            doc_row = db.get_document_record_by_id(self.conn, doc_id)
            doc_name = Path(doc_row[1].decode('utf-8')).name if doc_row else f"Document #{doc_id}"

            chunk_records = []
            for cid, c_data, is_enc, seq in rows:
                if is_enc:
                    if self.encryptor.is_enabled:
                        try:
                            txt = self.encryptor.decrypt(c_data)
                        except Exception:
                            continue
                    else:
                        continue
                else:
                    txt = c_data.decode('utf-8') if isinstance(c_data, bytes) else str(c_data)
                chunk_records.append((cid, txt, seq))

            if not chunk_records:
                return {"nodes_created": 0, "relationships_created": 0, "chunks_processed": 0}

            total_nodes = 0
            total_rels = 0
            processed_chunk_ids: List[int] = []
            build_started_at = time.time()

            # A helper that fires an enriched progress event for this document.
            # `phase_details` gets merged into the standard payload so callers
            # can distinguish single-pass / rolling-batch / legacy chunk modes.
            def _emit_doc_progress(fraction: float, message: str, **extra: Any) -> None:
                details: Dict[str, Any] = {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "phase": extra.pop("phase", effective_mode),
                    "nodes_created": total_nodes,
                    "relationships_created": total_rels,
                    "chunks_processed": len(processed_chunk_ids),
                    "chunks_total": len(chunk_records),
                    "elapsed_seconds": round(time.time() - build_started_at, 3),
                }
                details.update(extra)
                self._invoke_progress(progress_callback, fraction, message, details)

            def _resolve_effective_mode() -> str:
                if mode != 'auto':
                    return mode
                budget = self._resolve_context_token_budget()
                usable = max(512, int(budget * self.CONTEXT_BUDGET_FRACTION))
                # Full-document text (prefer reconstructed doc; fall back to chunk join).
                try:
                    full_text = self.store.reconstruct_document_text(doc_id)
                except Exception:
                    full_text = None
                if not full_text:
                    full_text = "\n\n".join(c[1] for c in chunk_records)
                tokens = self._count_tokens(full_text)
                return 'document' if tokens <= usable else 'rolling_batches'

            effective_mode = _resolve_effective_mode()

            if effective_mode == 'document':
                if stop_event and stop_event.is_set():
                    return {"nodes_created": 0, "relationships_created": 0, "chunks_processed": 0, "stopped": True}

                full_text = self.store.reconstruct_document_text(doc_id)
                if not full_text:
                    full_text = "\n\n".join(c[1] for c in chunk_records)

                doc_tokens = self._count_tokens(full_text)
                status = f"Extracting graph for full document '{doc_name}' ({len(chunk_records)} chunks in 1 pass)..."
                ASCIIColors.info(status)
                _emit_doc_progress(
                    0.5, status,
                    phase="document_single_pass",
                    doc_tokens=doc_tokens,
                    total_batches=1, batch_index=1,
                )

                cids = [c[0] for c in chunk_records]
                n_cnt, r_cnt = self._extract_and_insert_graph(
                    text=full_text,
                    chunk_ids=cids,
                    guidance=guidance,
                    source_label=f"Document '{doc_name}'"
                )
                total_nodes += n_cnt
                total_rels += r_cnt
                processed_chunk_ids.extend(cids)
                db.mark_chunks_graph_processed(self.conn, cids)
                self.conn.commit()
                _emit_doc_progress(
                    1.0, f"Finished full document '{doc_name}' (+{n_cnt} nodes, +{r_cnt} relationships).",
                    phase="document_single_pass", doc_tokens=doc_tokens,
                    total_batches=1, batch_index=1, completed=True,
                )

            elif effective_mode == 'rolling_batches':
                if stop_event and stop_event.is_set():
                    return {"nodes_created": 0, "relationships_created": 0, "chunks_processed": 0, "stopped": True}

                # Reconstruct the full document text, then split it into
                # token-bounded batches. This is text-level (not chunk-level)
                # splitting so a long paragraph spanning multiple chunks stays
                # coherent within one batch.
                try:
                    full_text = self.store.reconstruct_document_text(doc_id)
                except Exception:
                    full_text = None
                if not full_text:
                    full_text = "\n\n".join(c[1] for c in chunk_records)

                budget = self._resolve_context_token_budget()
                # Reserve some headroom for the prompt scaffolding + prior-triplet
                # summary, so the *text* slice takes ~50% of the budget.
                batch_token_limit = max(512, int(budget * 0.5))
                batches = self._split_text_to_token_limit(full_text, batch_token_limit)
                if not batches:
                    batches = [full_text]

                # All chunks of this document are eligible evidence for every
                # batch's triplets (provenance is approximate at document level).
                doc_cids = [c[0] for c in chunk_records]
                accumulator: Dict[str, Any] = {"nodes": [], "relationships": []}
                total_batches = len(batches)

                ASCIIColors.info(
                    f"Document '{doc_name}' exceeds the context budget; processing in "
                    f"{total_batches} rolling batch(es) (<= {batch_token_limit} tokens/batch)."
                )
                _emit_doc_progress(
                    0.0,
                    f"Splitting '{doc_name}' into {total_batches} rolling batch(es) "
                    f"(<= {batch_token_limit} tokens/batch).",
                    phase="rolling_batch", total_batches=total_batches,
                    batch_index=0, batch_token_limit=batch_token_limit,
                )

                for b_idx, batch_text in enumerate(batches, 1):
                    if stop_event and stop_event.is_set():
                        return {
                            "nodes_created": total_nodes,
                            "relationships_created": total_rels,
                            "chunks_processed": len(processed_chunk_ids),
                            "stopped": True,
                        }

                    status = f"Extracting rolling batch {b_idx}/{total_batches} of '{doc_name}'..."
                    ASCIIColors.info(status)
                    _emit_doc_progress(
                        (b_idx - 1) / total_batches, status,
                        phase="rolling_batch", total_batches=total_batches,
                        batch_index=b_idx, batch_token_limit=batch_token_limit,
                        batch_tokens=self._count_tokens(batch_text),
                        prior_nodes_known=len(accumulator.get("nodes", [])),
                        prior_relationships_known=len(accumulator.get("relationships", [])),
                    )

                    # 1. Extract triplets for this batch, using the rolling
                    #    accumulator as reference context.
                    batch_triplets = self._extract_triplets(
                        text=batch_text,
                        guidance=guidance,
                        source_label=f"Batch {b_idx}/{total_batches} of '{doc_name}'",
                        prior_triplets=accumulator if b_idx > 1 else None,
                    )

                    # 2. Fuse the batch's triplets into the graph (with entity
                    #    resolution / LLM disambiguation on ambiguous matches).
                    n_cnt, r_cnt, _ = self._fuse_triplets_into_graph(
                        batch_triplets,
                        chunk_ids=doc_cids,
                        source_label=f"Batch {b_idx}/{total_batches} of '{doc_name}'",
                    )
                    total_nodes += n_cnt
                    total_rels += r_cnt

                    # 3. Fold new triplets into the accumulator for the next batch.
                    self._merge_triplets(accumulator, batch_triplets)
                    self.conn.commit()
                    _emit_doc_progress(
                        b_idx / total_batches,
                        f"Completed batch {b_idx}/{total_batches} of '{doc_name}' "
                        f"(+{n_cnt} nodes, +{r_cnt} relationships).",
                        phase="rolling_batch", total_batches=total_batches,
                        batch_index=b_idx, batch_token_limit=batch_token_limit,
                        batch_nodes=n_cnt, batch_relationships=r_cnt,
                        batch_completed=True,
                        batch_completed_index=b_idx,
                    )

                processed_chunk_ids.extend(doc_cids)
                db.mark_chunks_graph_processed(self.conn, doc_cids)
                self.conn.commit()

            elif effective_mode == 'batch_chunks':
                step = max(1, chunks_per_batch)
                total_batches = (len(chunk_records) + step - 1) // step
                for b_idx in range(0, len(chunk_records), step):
                    if stop_event and stop_event.is_set():
                        break

                    slice_records = chunk_records[b_idx:b_idx + step]
                    slice_text = "\n\n".join(f"[Section {c[2]}]:\n{c[1]}" for c in slice_records)
                    slice_cids = [c[0] for c in slice_records]

                    cur_batch_num = (b_idx // step) + 1
                    status = f"Extracting batch {cur_batch_num}/{total_batches} for '{doc_name}'..."
                    _emit_doc_progress(
                        cur_batch_num / total_batches, status,
                        phase="batch_chunks", total_batches=total_batches,
                        batch_index=cur_batch_num, chunks_per_batch=step,
                    )

                    n_cnt, r_cnt = self._extract_and_insert_graph(
                        text=slice_text,
                        chunk_ids=slice_cids,
                        guidance=guidance,
                        source_label=f"Batch {cur_batch_num}/{total_batches} of '{doc_name}'"
                    )
                    total_nodes += n_cnt
                    total_rels += r_cnt
                    processed_chunk_ids.extend(slice_cids)
                    db.mark_chunks_graph_processed(self.conn, slice_cids)
                    self.conn.commit()
                    _emit_doc_progress(
                        cur_batch_num / total_batches,
                        f"Completed batch {cur_batch_num}/{total_batches} of '{doc_name}' "
                        f"(+{n_cnt} nodes, +{r_cnt} relationships).",
                        phase="batch_chunks", total_batches=total_batches,
                        batch_index=cur_batch_num, chunks_per_batch=step,
                        batch_nodes=n_cnt, batch_relationships=r_cnt,
                    )

            else:  # 'chunk' mode
                for idx, (cid, txt, seq) in enumerate(chunk_records):
                    if stop_event and stop_event.is_set():
                        break

                    status = f"Extracting chunk {idx+1}/{len(chunk_records)} of '{doc_name}'..."
                    _emit_doc_progress(
                        (idx + 1) / len(chunk_records), status,
                        phase="chunk", total_batches=len(chunk_records),
                        batch_index=idx + 1, chunk_id=cid,
                    )

                    n_cnt, r_cnt = self._extract_and_insert_graph(
                        text=txt,
                        chunk_ids=[cid],
                        guidance=guidance,
                        source_label=f"Chunk #{cid} of '{doc_name}'"
                    )
                    total_nodes += n_cnt
                    total_rels += r_cnt
                    processed_chunk_ids.append(cid)
                    db.mark_chunks_graph_processed(self.conn, [cid])
                    self.conn.commit()
                    _emit_doc_progress(
                        (idx + 1) / len(chunk_records),
                        f"Completed chunk {idx+1}/{len(chunk_records)} of '{doc_name}' "
                        f"(+{n_cnt} nodes, +{r_cnt} relationships).",
                        phase="chunk", total_batches=len(chunk_records),
                        batch_index=idx + 1, chunk_id=cid,
                        batch_nodes=n_cnt, batch_relationships=r_cnt,
                    )

            return {
                "nodes_created": total_nodes,
                "relationships_created": total_rels,
                "chunks_processed": len(processed_chunk_ids),
                "stopped": bool(stop_event and stop_event.is_set())
            }

    def build_graph_for_all_documents(
        self,
        guidance: Optional[str] = None,
        progress_callback: Optional[ProgressCallback] = None,
        mode: Literal['auto', 'document', 'batch_chunks', 'chunk'] = 'auto',
        chunks_per_batch: int = 5,
        stop_event: Optional[threading.Event] = None,
        resume: bool = True
    ) -> Dict[str, Any]:
        """
        Builds knowledge graph across documents in the store with real-time cancellation
        and resume support.

        The default `mode='auto'` processes each document adaptively: a document
        whose text fits within 60% of the model context window is extracted in a
        single pass, while larger documents are split and extracted in rolling
        batches (ontology + previously extracted triplets as reference), then
        fused into the graph with entity deduplication.
        """
        with self.store._instance_lock, self.store._optional_file_lock_context("build_graph_for_all_documents"):
            if not resume:
                self.conn.execute("UPDATE chunks SET graph_processed_at = NULL")
                self.conn.commit()

            cursor = self.conn.execute("SELECT COUNT(DISTINCT doc_id) FROM chunks")
            total_docs = cursor.fetchone()[0] or 0

            cursor = self.conn.execute("SELECT DISTINCT doc_id FROM chunks WHERE graph_processed_at IS NULL ORDER BY doc_id ASC")
            pending_doc_ids = [row[0] for row in cursor.fetchall()]

            if not pending_doc_ids:
                if resume and total_docs > 0:
                    status_done = "All documents are already indexed into the knowledge graph."
                    ASCIIColors.info(status_done)
                    self._invoke_progress(
                        progress_callback, 1.0, status_done,
                        {
                            "phase": "all_completed",
                            "total_docs": total_docs,
                            "pending_docs": 0,
                            "completed": True,
                            "all_completed": True,
                        },
                    )
                    return {"nodes_created": 0, "relationships_created": 0, "chunks_processed": 0, "all_completed": True}
                else:
                    cursor = self.conn.execute("SELECT DISTINCT doc_id FROM chunks ORDER BY doc_id ASC")
                    pending_doc_ids = [row[0] for row in cursor.fetchall()]

            pending_count = len(pending_doc_ids)
            already_processed_count = max(0, total_docs - pending_count)

            if pending_count == 0:
                ASCIIColors.warning("No documents available to build graph from.")
                return {"nodes_created": 0, "relationships_created": 0, "chunks_processed": 0}

            ASCIIColors.info(f"Building knowledge graph: {pending_count} pending doc(s) out of {total_docs} total [Mode: {mode.upper()}]...")

            total_nodes = 0
            total_rels = 0
            total_chunks_processed = 0
            was_stopped = False

            all_started_at = time.time()

            for d_idx, doc_id in enumerate(pending_doc_ids, 1):
                if stop_event and stop_event.is_set():
                    was_stopped = True
                    break

                doc_row = db.get_document_record_by_id(self.conn, doc_id)
                doc_name = Path(doc_row[1].decode('utf-8')).name if doc_row else f"Doc #{doc_id}"
                current_doc_num = already_processed_count + d_idx

                def _sub_progress(fraction, message, details=None):
                    overall_progress = max(0.0, min(1.0, ((current_doc_num - 1) + fraction) / max(1, total_docs)))
                    merged_details: Dict[str, Any] = {
                        "doc_index": current_doc_num,
                        "total_docs": total_docs,
                        "pending_docs": pending_count,
                        "overall_nodes_created": total_nodes,
                        "overall_relationships_created": total_rels,
                        "overall_chunks_processed": total_chunks_processed,
                        "elapsed_seconds": round(time.time() - all_started_at, 3),
                    }
                    if isinstance(details, dict):
                        merged_details.update(details)
                    self._invoke_progress(
                        progress_callback, overall_progress,
                        f"[{current_doc_num}/{total_docs}] {message}", merged_details
                    )

                stats = self.build_graph_for_document(
                    doc_id=doc_id,
                    guidance=guidance,
                    mode=mode,
                    chunks_per_batch=chunks_per_batch,
                    progress_callback=_sub_progress,
                    stop_event=stop_event,
                    resume=resume
                )

                total_nodes += stats["nodes_created"]
                total_rels += stats["relationships_created"]
                total_chunks_processed += stats["chunks_processed"]
                self.conn.commit()

                if stats.get("stopped") or (stop_event and stop_event.is_set()):
                    was_stopped = True
                    break

                overall_doc_progress = max(0.0, min(1.0, current_doc_num / max(1, total_docs)))
                status_msg = f"[{current_doc_num}/{total_docs}] '{doc_name}': +{stats['nodes_created']} nodes, +{stats['relationships_created']} edges"
                ASCIIColors.info(status_msg)
                self._invoke_progress(
                    progress_callback, overall_doc_progress, status_msg,
                    {
                        "phase": "document_completed",
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "doc_index": current_doc_num,
                        "total_docs": total_docs,
                        "pending_docs": pending_count,
                        "document_nodes_created": stats["nodes_created"],
                        "document_relationships_created": stats["relationships_created"],
                        "document_chunks_processed": stats["chunks_processed"],
                        "overall_nodes_created": total_nodes,
                        "overall_relationships_created": total_rels,
                        "overall_chunks_processed": total_chunks_processed,
                        "elapsed_seconds": round(time.time() - all_started_at, 3),
                        "completed": True,
                    },
                )

            self.conn.commit()

            final_elapsed = round(time.time() - all_started_at, 3)
            if was_stopped:
                ASCIIColors.warning(f"Graph build paused: {total_nodes} nodes, {total_rels} relationships saved to disk. Ready to resume.")
                self._invoke_progress(
                    progress_callback, 1.0,
                    f"Graph build paused ({total_nodes} nodes, {total_rels} relationships saved; resumable).",
                    {
                        "phase": "paused",
                        "total_docs": total_docs,
                        "overall_nodes_created": total_nodes,
                        "overall_relationships_created": total_rels,
                        "overall_chunks_processed": total_chunks_processed,
                        "elapsed_seconds": final_elapsed,
                        "stopped": True,
                    },
                )
            else:
                ASCIIColors.success(f"Graph build finished: {total_nodes} nodes, {total_rels} relationships across {total_chunks_processed} chunks permanently saved.")
                self._invoke_progress(
                    progress_callback, 1.0,
                    f"Graph build finished: {total_nodes} nodes, {total_rels} relationships across {total_chunks_processed} chunks.",
                    {
                        "phase": "finished",
                        "total_docs": total_docs,
                        "overall_nodes_created": total_nodes,
                        "overall_relationships_created": total_rels,
                        "overall_chunks_processed": total_chunks_processed,
                        "elapsed_seconds": final_elapsed,
                        "completed": True,
                    },
                )

            return {
                "nodes_created": total_nodes,
                "relationships_created": total_rels,
                "chunks_processed": total_chunks_processed,
                "stopped": was_stopped
            }
        
    def _fuse_or_create_node(
        self,
        label: str,
        properties: Dict[str, Any],
        query_vector: Optional[Any] = None,
    ) -> int:
        id_key, id_value = self._get_node_identifying_parts(properties)
        if id_key and id_value:
            sig = f"{label}:{id_key}:{id_value.strip().lower()}"
            existing_node_id = db.get_graph_node_by_signature(self.conn, sig)
            if existing_node_id is not None:
                # The signature fast-path is only SAFE when the new node's
                # properties do not conflict with the existing node's. Two
                # same-label entities sharing an identifying value can still be
                # DIFFERENT real-world things (e.g. "Apple" the fruit vs "Apple"
                # the company, or "Paris" the city vs the person) — we must not
                # silently collapse them. If the properties are compatible, we
                # merge directly; if they conflict, we ask the LLM.
                existing_details = db.get_node_details_db(self.conn, existing_node_id)
                existing_props = (existing_details or {}).get("properties") or {}
                if not self._properties_conflict(existing_props, properties):
                    db.update_graph_node_properties_db(self.conn, existing_node_id, properties, merge_strategy="overwrite_all")
                    return existing_node_id
                if self._llm_entities_are_same(existing_props, properties, label):
                    # LLM confirms it IS the same entity: merge + remember alias.
                    other_identifiers = list(existing_props.get("other_identifiers", []))
                    if id_value and id_value not in other_identifiers:
                        other_identifiers.append(id_value)
                    merged_props = {**existing_props, **properties}
                    merged_props["other_identifiers"] = sorted(set(other_identifiers))
                    db.update_graph_node_properties_db(self.conn, existing_node_id, merged_props, merge_strategy="overwrite_all")
                    return existing_node_id
                # LLM says they are DIFFERENT entities despite the shared surface
                # name: fall through and create a distinct node with an
                # unambiguous association (append a distinguishing suffix to the
                # identifying value so it does not collide with the existing one).

        # Reuse a precomputed embedding when available (batched graph-building
        # path) so we don't issue one model-server vectorization per node.
        if query_vector is None:
            temp_text_to_embed = f"An entity of type {label} with properties {json.dumps(properties)}."
            query_vector = self.embedder.vectorize([temp_text_to_embed])[0]
        candidate_ids = db.search_graph_nodes_by_vector(self.conn, query_vector, top_k=3)

        for candidate_id in candidate_ids:
            candidate_details = db.get_node_details_db(self.conn, candidate_id)
            if not candidate_details or candidate_details['label'] != label: continue
            try:
                existing_props = candidate_details['properties']
                if not self._llm_entities_are_same(existing_props, properties, label):
                    continue
                other_identifiers = list(existing_props.get("other_identifiers", []))
                new_id_key, new_id_value = self._get_node_identifying_parts(properties)
                if new_id_value and new_id_value not in other_identifiers:
                    other_identifiers.append(new_id_value)
                merged_props = {**existing_props, **properties}
                merged_props["other_identifiers"] = sorted(set(other_identifiers))
                db.update_graph_node_properties_db(self.conn, candidate_id, merged_props, merge_strategy="overwrite_all")
                return candidate_id
            except Exception:
                continue

        if "other_identifiers" not in properties:
            properties["other_identifiers"] = []

        sig = f"{label}:{id_key}:{id_value.strip().lower()}" if id_key and id_value else f"unidentified:{label}:{uuid.uuid4()}"
        # If the signature already collides with an unrelated node (LLM said the
        # two are different, or the fast-path fell through), we must produce a
        # distinct unique signature so we can create a NEW node.
        if id_key and id_value and db.get_graph_node_by_signature(self.conn, sig):
            sig = f"{sig}:disambiguated:{uuid.uuid4()}"
        new_node_id = db.add_or_update_graph_node(self.conn, label, properties, sig)
        return new_node_id

    def _properties_conflict(self, prop_a: Dict[str, Any], prop_b: Dict[str, Any]) -> bool:
        """Heuristic: do two property dicts clearly describe *different* entities?

        Flags a conflict only when there is a non-trivial disagreement on a
        descriptive property shared by both — e.g. `type: Fruit` vs `type: Company`.
        Matching identifying_value alone never constitutes a conflict (that's the
        whole point of the fast path). Lists and dicts are skipped.
        """
        if not isinstance(prop_a, dict) or not isinstance(prop_b, dict):
            return False
        ignore_keys = {"identifying_value", "other_identifiers"}
        shared_keys = (set(prop_a) & set(prop_b)) - ignore_keys
        if not shared_keys:
            return False
        # If the ontology label itself distinguishes entities, most conflicts
        # will already be avoided. We still guard against a same-label collision
        # where a strong discriminator differs.
        for key in shared_keys:
            a, b = prop_a.get(key), prop_b.get(key)
            if isinstance(a, (list, dict)) or isinstance(b, (list, dict)):
                continue
            if a is None or b is None:
                continue
            a_norm = str(a).strip().lower()
            b_norm = str(b).strip().lower()
            if not a_norm or not b_norm or a_norm == b_norm:
                continue
            # A single shared field that disagrees meaningfully is treated as a
            # conflict warranting an LLM check — but only for fields that look
            # like discriminators (short categorical values, not long prose).
            if len(a_norm) <= 40 and len(b_norm) <= 40:
                return True
        return False

    def _llm_entities_are_same(self, props_a: Dict[str, Any], props_b: Dict[str, Any], label: str) -> bool:
        """Ask the LLM whether two same-label entities denote the same real-world
        thing. Returns False on any failure (conservative — never merges on error)."""
        try:
            prompt = self._get_entity_fusion_prompt(props_a, props_b, label)
            system_prompt = "You are an entity resolution expert. Compare two entities and determine if they are identical."
            raw_response = self.llm_generator(prompt=prompt, system_prompt=system_prompt, json_mode=True)
            if not raw_response:
                return False
            decision = robust_json_parser(raw_response)
            return bool(isinstance(decision, dict) and decision.get("is_same") is True)
        except Exception:
            return False

    def _get_node_identifying_parts(self, properties: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        if not isinstance(properties, dict): return None, None
        if "identifying_value" in properties and properties["identifying_value"]:
            return "identifying_value", str(properties["identifying_value"])
        for key in ["name", "title", "id", "identifier"]:
            if key in properties and properties[key]:
                return key, str(properties[key])
        for key, value in sorted(properties.items()):
            if isinstance(value, (str, int, float)) and value:
                return key, str(value)
        return None, None

    def _build_node_embed_text(self, label: str, properties: Dict[str, Any]) -> str:
        """Builds the canonical text used to embed a graph node (label + properties)."""
        prop_strings = [
            f"{key} is {value}"
            for key, value in properties.items()
            if isinstance(value, (str, int, float))
        ]
        if prop_strings:
            return f"An entity of type {label} where {' and '.join(prop_strings)}."
        return f"An entity of type {label}."

    def _vectorize_texts_batched(self, texts: List[str], batch_size: int = 32) -> List[Any]:
        """Embed a list of texts using the shared vectorizer in bounded batches.

        This collapses what used to be one model-server round-trip *per node* into
        a handful of batched requests, drastically cutting the number of
        ``Enqueued vectorization request`` calls emitted during graph building.

        Uses ``self._node_embed_cache`` so a node text that was already embedded
        (common across rolling batches, where the LLM re-emits the same entities)
        is served from cache instead of hitting the model server again. Only cache
        misses are batched and sent through the embedder.

        Returns a list of per-text vectors aligned 1:1 with ``texts``.
        """
        if not texts:
            return []
        cache = self._node_embed_cache
        # Resolve cached vectors first; collect the misses.
        results: List[Any] = [None] * len(texts)
        miss_indices: List[int] = []
        miss_texts: List[str] = []
        for idx, text in enumerate(texts):
            cached = cache.get(text)
            if cached is not None:
                results[idx] = cached
            else:
                miss_indices.append(idx)
                miss_texts.append(text)

        if miss_texts:
            step = max(1, int(batch_size))
            for i in range(0, len(miss_texts), step):
                chunk = miss_texts[i:i + step]
                batch_vecs = self.embedder.vectorize(chunk)
                for j, v in enumerate(batch_vecs):
                    target_idx = miss_indices[i + j]
                    results[target_idx] = v
                    cache[miss_texts[i + j]] = v
        return results

    def _vectorize_and_store_node_update(self, node_id: int, label: str, properties: Dict[str, Any]):
        try:
            text_to_embed = self._build_node_embed_text(label, properties)
            vector = self.embedder.vectorize([text_to_embed])[0]
            db.update_node_vector(self.conn, node_id, vector)
        except Exception as e:
            ASCIIColors.warning(f"Could not generate or store vector for node {node_id}: {e}")

    def query_sparql(self, sparql_query: str, enable_reasoning: bool = False) -> Dict[str, Any]:
        """
        Executes a W3C SPARQL 1.1 query against the graph database.
        When enable_reasoning=True, applies RDFS and OWL forward-chaining prior to query execution.
        """
        with self.store._instance_lock, self.store._optional_file_lock_context(f"query_sparql: {sparql_query[:30]}"):
            return self.sparql_engine.execute_query(sparql_query, enable_reasoning=enable_reasoning, tbox=self.tbox)

    def execute_sparql_update(self, sparql_update: str) -> Dict[str, Any]:
        """
        Executes a W3C SPARQL 1.1 UPDATE command (INSERT DATA, DELETE DATA, DELETE WHERE)
        and synchronizes changes with SQLite graph tables.
        """
        with self.store._instance_lock, self.store._optional_file_lock_context("execute_sparql_update"):
            return self.sparql_engine.execute_update(sparql_update)

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Returns standard function-calling tool schemas for LLM memory manipulation."""
        return self.memory.get_llm_tool_definitions()

    def dispatch_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Executes a function-calling tool requested by the LLM."""
        return self.memory.dispatch_llm_tool(tool_name, arguments)

    def query_graph(self, natural_language_query: str, output_mode: str = "chunks_summary", top_k_nodes: int = 5) -> Any:
        with self.store._instance_lock, self.store._optional_file_lock_context(f"query_graph: {natural_language_query[:30]}"):
            if output_mode not in ["chunks_summary", "graph_only", "full"]: raise ValueError("Invalid output_mode.")

            query_vector = self.embedder.vectorize([natural_language_query])[0]
            seed_node_ids = db.search_graph_nodes_by_vector(self.conn, query_vector, top_k_nodes)
            if not seed_node_ids:
                return self._empty_query_result(output_mode)

            parsed_guidance = {}
            try:
                system_prompt = "You are a natural language query parser for knowledge graphs. Extract seed entities and relations into JSON."
                raw_llm_response = self.llm_generator(
                    prompt=self._get_query_parsing_prompt(natural_language_query),
                    system_prompt=system_prompt,
                    json_mode=True
                )
                parsed_guidance = robust_json_parser(raw_llm_response)
            except Exception:
                pass

            max_depth = parsed_guidance.get("max_depth", 2)
            target_rels = parsed_guidance.get("target_relationships") or [{"type": None, "direction": "any"}]
            target_labels = parsed_guidance.get("target_node_labels") or []

            subgraph_nodes: Dict[int, Dict[str, Any]] = {}
            subgraph_rels: Dict[int, Dict[str, Any]] = {}
            queue: List[Tuple[int, int]] = [(seed_id, 0) for seed_id in seed_node_ids]
            visited: Set[int] = set(seed_node_ids)

            for seed_id in seed_node_ids:
                if details := db.get_node_details_db(self.conn, seed_id): subgraph_nodes[seed_id] = details

            head = 0
            while head < len(queue):
                current_node_id, current_depth = queue[head]; head += 1
                if current_depth >= max_depth: continue

                for rel_spec in target_rels:
                    for rel in db.get_relationships_for_node_db(self.conn, current_node_id, rel_spec.get("type"), rel_spec.get("direction", "any"), limit=100):
                        subgraph_rels[rel["relationship_id"]] = rel
                        neighbor_info = rel.get("target_node") if rel["source_node_id"] == current_node_id else rel.get("source_node")
                        if neighbor_info:
                            neighbor_id, neighbor_label = neighbor_info["node_id"], neighbor_info["label"]
                            if target_labels and neighbor_label not in target_labels: continue
                            if neighbor_id not in subgraph_nodes: subgraph_nodes[neighbor_id] = neighbor_info
                            if neighbor_id not in visited:
                                queue.append((neighbor_id, current_depth + 1))
                                visited.add(neighbor_id)

            final_graph_data = {"nodes": list(subgraph_nodes.values()), "relationships": list(subgraph_rels.values())}
            return self._format_query_output(final_graph_data, output_mode)

    def query_graph_hybrid(
        self,
        query_text: str,
        top_k: int = 5,
        dense_weight: float = 0.4,
        bm25_weight: float = 0.3,
        graph_weight: float = 0.3,
        rrf_k: int = 60,
        min_relevance_percent: float = 0.0
    ) -> Dict[str, Any]:
        """
        Unified Tri-Modal Retrieval combining Graph Traversal (SPARQL/Neighborhood),
        Dense Vector Similarity, and Sparse BM25 Lexical search via Reciprocal Rank Fusion
        with standardized 0-100 relevance grades and threshold filtering.
        """
        with self.store._instance_lock, self.store._optional_file_lock_context(f"query_graph_hybrid: {query_text[:30]}"):
            graph_result = self.query_graph(query_text, output_mode="full", top_k_nodes=top_k)
            graph_chunks = graph_result.get("chunks", []) if isinstance(graph_result, dict) else []

            dense_chunks = self.store.query(query_text, top_k=top_k * 2)

            from ..search.bm25 import BM25Retriever
            from ..search.fusion import reciprocal_rank_fusion
            bm25_retriever = BM25Retriever(self.conn)
            bm25_chunks = bm25_retriever.search(query_text, top_k=top_k * 2)

            fused_chunks = reciprocal_rank_fusion(
                ranked_lists=[dense_chunks, bm25_chunks, graph_chunks],
                weights=[dense_weight, bm25_weight, graph_weight],
                k=rrf_k,
                top_k=top_k,
                min_relevance_percent=min_relevance_percent
            )

            return {
                "query": query_text,
                "ranked_chunks": fused_chunks,
                "subgraph": graph_result.get("graph", {"nodes": [], "relationships": []}) if isinstance(graph_result, dict) else {}
            }

    def _empty_query_result(self, output_mode: str) -> Any:
        if output_mode == "chunks_summary": return []
        if output_mode == "graph_only": return {"nodes": [], "relationships": []}
        if output_mode == "full": return {"graph": {"nodes": [], "relationships": []}, "chunks": []}
        return None

    def _format_query_output(self, graph_data: Dict[str, Any], output_mode: str) -> Any:
        if output_mode in ["chunks_summary", "full"] and graph_data.get("nodes"):
            node_ids = [n["node_id"] for n in graph_data["nodes"]]
            node_to_chunks = db.get_chunk_ids_for_nodes_db(self.conn, node_ids)
            all_chunk_ids = {cid for ids in node_to_chunks.values() for cid in ids}

            chunk_details = db.get_chunk_details_db(self.conn, list(all_chunk_ids), self.encryptor) if all_chunk_ids else []
            for chunk in chunk_details:
                chunk["linked_graph_nodes"] = [
                    {"node_id": n_id, "label": next((n['label'] for n in graph_data['nodes'] if n['node_id'] == n_id), 'Unknown')}
                    for n_id, c_ids in node_to_chunks.items() if chunk["chunk_id"] in c_ids
                ]
            if output_mode == "chunks_summary": return chunk_details
            if output_mode == "full": return {"graph": graph_data, "chunks": chunk_details}

        if output_mode == "graph_only": return graph_data
        if output_mode == "full": return {"graph": graph_data, "chunks": []}
        return []

    def add_node(self, label: str, properties: Dict[str, Any]) -> int:
        with self.store._instance_lock, self.store._optional_file_lock_context("add_node"):
            if "other_identifiers" not in properties:
                properties["other_identifiers"] = []
            id_key, id_value = self._get_node_identifying_parts(properties)
            sig = f"{label}:{id_key}:{id_value.strip().lower()}" if id_key and id_value else f"manual:{label}:{uuid.uuid4()}"
            try:
                self.conn.execute("BEGIN")
                node_id = db.add_or_update_graph_node(self.conn, label, properties, sig)
                enc = self.store.encryptor
                if enc.is_enabled:
                    self.conn.execute(
                        "UPDATE graph_nodes SET node_label = ?, node_properties = ?, unique_signature = ? WHERE node_id = ?",
                        (
                            enc.encrypt_metadata_scalar(label),
                            enc.encrypt_metadata_scalar(json.dumps(properties)),
                            enc.encrypt_metadata_scalar(sig),
                            node_id,
                        ),
                    )
                self._vectorize_and_store_node_update(node_id, label, properties)
                self.conn.commit()
                ASCIIColors.success(f"Node added successfully with ID: {node_id}")
                return node_id
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise GraphError(f"Error adding node: {e}") from e

    def get_node_details(self, node_id: int) -> Optional[Dict[str, Any]]:
        with self.store._instance_lock:
            return db.get_node_details_db(self.conn, node_id)

    def get_all_nodes(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Returns all graph nodes up to the specified limit."""
        with self.store._instance_lock:
            try:
                cursor = self.conn.execute(
                    "SELECT node_id, node_label, node_properties, unique_signature FROM graph_nodes LIMIT ?",
                    (limit,)
                )
                enc = self.store.encryptor
                nodes = []
                for row in cursor.fetchall():
                    label = enc.decrypt_metadata_scalar(row[1])
                    props_raw = enc.decrypt_metadata_scalar(row[2]) if row[2] else None
                    sig = enc.decrypt_metadata_scalar(row[3])
                    nodes.append({
                        "node_id": row[0],
                        "label": label,
                        "properties": json.loads(props_raw) if props_raw else {},
                        "unique_signature": sig
                    })
                return nodes
            except sqlite3.Error as e:
                raise GraphDBError(f"Error fetching all nodes: {e}") from e

    def get_all_nodes_for_visualization(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Alias for get_all_nodes to support graph visualization pipelines."""
        return self.get_all_nodes(limit=limit)

    def get_all_relationships_for_visualization(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Alias for get_all_relationships to support graph visualization pipelines."""
        return self.get_all_relationships(limit=limit)

    def clear_graph(self) -> None:
        """Removes ALL graph nodes, relationships and chunk-provenance links.

        Also marks every chunk as not-yet-graph-processed so a subsequent
        ``build_graph_for_all_documents()`` rebuilds the graph from scratch.
        Used by the "Rebuild Graph" action in the graph studio UI.
        """
        with self.store._instance_lock, self.store._optional_file_lock_context("clear_graph"):
            try:
                self.conn.execute("DELETE FROM graph_relationships")
                self.conn.execute("DELETE FROM node_chunk_links")
                self.conn.execute("DELETE FROM graph_nodes")
                self.conn.execute("UPDATE chunks SET graph_processed_at = NULL")
                self.conn.commit()
                ASCIIColors.info("Graph cleared (all nodes, relationships and chunk links removed).")
            except sqlite3.Error as e:
                self.conn.rollback()
                raise GraphDBError(f"Failed to clear graph: {e}") from e

    def remove_graph_elements_for_document(self, doc_id: int) -> None:
        """Removes the graph contribution of a single document.

        Deletes the document's chunk->node provenance links, then prunes any
        graph nodes that are no longer linked to ANY chunk (and the
        relationships touching those orphaned nodes). Nodes still referenced by
        other documents survive, so shared-store graphs stay correct.
        """
        with self.store._instance_lock, self.store._optional_file_lock_context(
            f"remove_graph_elements_for_document: {doc_id}"
        ):
            try:
                chunk_rows = self.conn.execute(
                    "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
                chunk_ids = [r[0] for r in chunk_rows]
                if not chunk_ids:
                    return

                placeholders = ",".join("?" for _ in chunk_ids)
                # Candidate nodes that were linked to this document's chunks.
                cand_rows = self.conn.execute(
                    f"SELECT DISTINCT node_id FROM node_chunk_links WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                ).fetchall()
                candidate_node_ids = [r[0] for r in cand_rows]

                # 1. Remove this document's provenance links.
                self.conn.execute(
                    f"DELETE FROM node_chunk_links WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                )

                # 2. Prune candidate nodes that are now orphaned (no remaining links).
                orphaned_node_ids: List[int] = []
                for nid in candidate_node_ids:
                    still_linked = self.conn.execute(
                        "SELECT 1 FROM node_chunk_links WHERE node_id = ? LIMIT 1", (nid,)
                    ).fetchone()
                    if still_linked is None:
                        orphaned_node_ids.append(nid)

                if orphaned_node_ids:
                    n_ph = ",".join("?" for _ in orphaned_node_ids)
                    # 3. Delete relationships touching orphaned nodes, then the nodes.
                    self.conn.execute(
                        f"DELETE FROM graph_relationships WHERE source_node_id IN ({n_ph}) OR target_node_id IN ({n_ph})",
                        orphaned_node_ids + orphaned_node_ids,
                    )
                    self.conn.execute(
                        f"DELETE FROM graph_nodes WHERE node_id IN ({n_ph})",
                        orphaned_node_ids,
                    )

                # 4. Ensure the document's chunks are eligible for graph rebuild.
                self.conn.execute(
                    f"UPDATE chunks SET graph_processed_at = NULL WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                )
                self.conn.commit()
                ASCIIColors.info(
                    f"Removed graph elements for document {doc_id}: "
                    f"{len(orphaned_node_ids)} orphaned node(s) pruned."
                )
            except sqlite3.Error as e:
                self.conn.rollback()
                raise GraphDBError(f"Failed to remove graph elements for document {doc_id}: {e}") from e

    def get_abox_graph(self, limit: int = 1000) -> Dict[str, Any]:
        """
        Returns the Assertional Box (ABox) instance graph:
        Contains actual individual entities and factual relationships extracted from documents.
        """
        with self.store._instance_lock:
            nodes = self.get_all_nodes(limit=limit)
            edges = self.get_all_relationships(limit=limit * 2)

            vis_nodes = []
            for n in nodes:
                lbl = n.get("label", "Node")
                name = str(n["properties"].get("name") or n["properties"].get("identifying_value") or n["properties"].get("title") or lbl)
                vis_nodes.append({
                    "id": n["node_id"],
                    "label": name[:28] + ("..." if len(name) > 28 else ""),
                    "title": f"[{lbl}] {name}",
                    "category": lbl,
                    "layer": "abox"
                })

            vis_edges = []
            for r in edges:
                vis_edges.append({
                    "id": r["relationship_id"],
                    "from": r["source_node_id"],
                    "to": r["target_node_id"],
                    "label": r["type"],
                    "layer": "abox"
                })

            return {"nodes": vis_nodes, "edges": vis_edges}

    def get_tbox_graph(self) -> Dict[str, Any]:
        """
        Returns the Terminological Box (TBox) ontology schema graph:
        Contains classes, subclass hierarchies, domain/range object properties,
        datatype attributes, and exclusivity constraints (owl:disjointWith).
        """
        classes = self.tbox.get_classes()
        class_id_map: Dict[str, int] = {}
        vis_nodes = []

        # Map attributes (datatype properties) to their domain classes
        class_attributes: Dict[str, List[str]] = {cls: [] for cls in classes}
        for prop_uri in sorted(list(self.tbox._datatype_properties)):
            p_name = prop_uri.split('/')[-1].split('#')[-1]
            dom, rng = self.tbox.get_property_domain_range(prop_uri)
            rng_name = rng.split('/')[-1].split('#')[-1] if rng else "string"
            if dom and dom in class_attributes:
                class_attributes[dom].append(f"+ {p_name} ({rng_name})")

        # 1. Create class nodes with embedded attributes
        for idx, cls_uri in enumerate(classes, start=100000):
            lbl = cls_uri.split('/')[-1].split('#')[-1]
            class_id_map[cls_uri] = idx
            class_id_map[lbl] = idx

            attrs = class_attributes.get(cls_uri, [])
            attr_block = ("\n────────────\n" + "\n".join(attrs[:4])) if attrs else ""
            display_label = f"«Class»\n{lbl}{attr_block}"

            vis_nodes.append({
                "id": idx,
                "label": display_label,
                "title": f"Ontology Class: {cls_uri}\nAttributes: {', '.join(attrs) if attrs else 'None'}",
                "category": "TBoxClass",
                "shape": "box",
                "margin": 12,
                "color": {"background": "#7c3aed", "border": "#ffffff", "highlight": {"background": "#9333ea", "border": "#38bdf8"}},
                "layer": "tbox",
                "uri": cls_uri,
                "raw_label": lbl
            })

        vis_edges = []
        edge_id_counter = 200000

        # 2. Subclass inheritance edges
        for cls_uri in classes:
            subclasses = self.tbox.get_subclasses(cls_uri, recursive=False)
            parent_id = class_id_map.get(cls_uri)
            for sub_uri in subclasses:
                child_id = class_id_map.get(sub_uri)
                if parent_id and child_id:
                    edge_id_counter += 1
                    vis_edges.append({
                        "id": edge_id_counter,
                        "from": child_id,
                        "to": parent_id,
                        "label": "subClassOf ▲",
                        "dashes": [6, 4],
                        "arrows": {"to": {"enabled": True, "scaleFactor": 1.2, "type": "triangle"}},
                        "color": {"color": "#c084fc", "highlight": "#e879f9"},
                        "layer": "tbox"
                    })

        # 3. Object properties (Domain -> Range)
        for prop_uri in sorted(list(self.tbox._object_properties)):
            p_name = prop_uri.split('/')[-1].split('#')[-1]
            dom, rng = self.tbox.get_property_domain_range(prop_uri)
            if dom and rng and dom in class_id_map and rng in class_id_map:
                edge_id_counter += 1
                # Detect characteristics
                char_tags = []
                prop_ref = URIRef(prop_uri)
                if (prop_ref, RDF.type, OWL.TransitiveProperty) in self.tbox.graph:
                    char_tags.append("Transitive")
                if (prop_ref, RDF.type, OWL.SymmetricProperty) in self.tbox.graph:
                    char_tags.append("Symmetric")
                if (prop_ref, RDF.type, OWL.FunctionalProperty) in self.tbox.graph:
                    char_tags.append("Functional")

                tag_suffix = f" [{', '.join(char_tags)}]" if char_tags else ""

                vis_edges.append({
                    "id": edge_id_counter,
                    "from": class_id_map[dom],
                    "to": class_id_map[rng],
                    "label": f"{p_name}{tag_suffix}",
                    "color": {"color": "#38bdf8", "highlight": "#06b6d4"},
                    "arrows": {"to": {"enabled": True, "scaleFactor": 0.9}},
                    "layer": "tbox",
                    "uri": prop_uri
                })

        # 4. Disjointness exclusivity edges
        for c1, _, c2 in self.tbox.graph.triples((None, OWL.disjointWith, None)):
            id1 = class_id_map.get(str(c1))
            id2 = class_id_map.get(str(c2))
            if id1 and id2 and id1 < id2:
                edge_id_counter += 1
                vis_edges.append({
                    "id": edge_id_counter,
                    "from": id1,
                    "to": id2,
                    "label": "⊘ disjointWith",
                    "dashes": [3, 3],
                    "color": {"color": "#f43f5e", "highlight": "#fb7185"},
                    "layer": "tbox"
                })

        # 5. Inverses (owl:inverseOf)
        seen_inverses = set()
        for p1, _, p2 in self.tbox.graph.triples((None, OWL.inverseOf, None)):
            pair = tuple(sorted([str(p1), str(p2)]))
            if pair in seen_inverses: continue
            seen_inverses.add(pair)
            dom1, rng1 = self.tbox.get_property_domain_range(str(p1))
            if dom1 and rng1 and dom1 in class_id_map and rng1 in class_id_map:
                edge_id_counter += 1
                p1_n = str(p1).split('/')[-1].split('#')[-1]
                p2_n = str(p2).split('/')[-1].split('#')[-1]
                vis_edges.append({
                    "id": edge_id_counter,
                    "from": class_id_map[dom1],
                    "to": class_id_map[rng1],
                    "label": f"⇄ {p1_n} / {p2_n}",
                    "dashes": [2, 2],
                    "color": {"color": "#34d399"},
                    "arrows": {"to": {"enabled": True}, "from": {"enabled": True}},
                    "layer": "tbox"
                })

        return {"nodes": vis_nodes, "edges": vis_edges}

    def get_unified_graph(self, limit: int = 1000) -> Dict[str, Any]:
        """
        Returns both TBox Schema and ABox Content, linking instances to classes with rdf:type edges.
        """
        abox = self.get_abox_graph(limit=limit)
        tbox = self.get_tbox_graph()

        tbox_node_labels = {n["label"].split("\n")[-1]: n["id"] for n in tbox["nodes"]}

        # Add rdf:type links connecting ABox instances to their TBox classes
        type_edges = []
        counter = 500000
        for an in abox["nodes"]:
            cat = an.get("category")
            if cat in tbox_node_labels:
                counter += 1
                type_edges.append({
                    "id": counter,
                    "from": an["id"],
                    "to": tbox_node_labels[cat],
                    "label": "rdf:type",
                    "dashes": [2, 2],
                    "color": {"color": "#94a3b8", "opacity": 0.4},
                    "layer": "type_link"
                })

        return {
            "nodes": tbox["nodes"] + abox["nodes"],
            "edges": tbox["edges"] + abox["edges"] + type_edges
        }

    def get_graph_info(self) -> Dict[str, Any]:
        """Returns diagnostic metadata about the graph store, node labels, and relationship counts."""
        with self.store._instance_lock:
            self.store._ensure_connection()
            cursor = self.conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM graph_nodes")
            total_nodes = cursor.fetchone()[0] or 0

            cursor.execute("SELECT COUNT(*) FROM graph_relationships")
            total_relationships = cursor.fetchone()[0] or 0

            cursor.execute("SELECT COUNT(*) FROM node_chunk_links")
            total_provenance_links = cursor.fetchone()[0] or 0

            cursor.execute("SELECT node_label, COUNT(*) FROM graph_nodes GROUP BY node_label")
            nodes_by_label = {row[0]: row[1] for row in cursor.fetchall()}

            cursor.execute("SELECT relationship_type, COUNT(*) FROM graph_relationships GROUP BY relationship_type")
            relationships_by_type = {row[0]: row[1] for row in cursor.fetchall()}

            ontology_info = None
            if self.ontology:
                if isinstance(self.ontology, dict):
                    ontology_info = {
                        "defined_node_types": list(self.ontology.get("nodes", {}).keys()),
                        "defined_relationship_types": list(self.ontology.get("relationships", {}).keys())
                    }
                else:
                    ontology_info = {"raw": str(self.ontology)[:300]}

            return {
                "graph_features_enabled": db.get_store_metadata(self.conn, self.GRAPH_FEATURES_ENABLED_KEY) == "true",
                "total_nodes": total_nodes,
                "total_relationships": total_relationships,
                "total_provenance_links": total_provenance_links,
                "nodes_by_label": nodes_by_label,
                "relationships_by_type": relationships_by_type,
                "ontology": ontology_info
            }

    def get_all_relationships(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Returns all graph relationships with source and target node metadata."""
        with self.store._instance_lock:
            try:
                sql = """
                SELECT r.relationship_id, r.source_node_id, r.target_node_id, r.relationship_type, r.relationship_properties,
                       s.node_label as source_label, s.node_properties as source_properties,
                       t.node_label as target_label, t.node_properties as target_properties
                FROM graph_relationships r
                JOIN graph_nodes s ON r.source_node_id = s.node_id
                JOIN graph_nodes t ON r.target_node_id = t.node_id
                LIMIT ?;
                """
                cursor = self.conn.execute(sql, (limit,))
                enc = self.store.encryptor
                relationships = []
                for row in cursor.fetchall():
                    rel_type = enc.decrypt_metadata_scalar(row[3])
                    rel_props_raw = enc.decrypt_metadata_scalar(row[4]) if row[4] else None
                    src_label = enc.decrypt_metadata_scalar(row[5])
                    src_props_raw = enc.decrypt_metadata_scalar(row[6]) if row[6] else None
                    tgt_label = enc.decrypt_metadata_scalar(row[7])
                    tgt_props_raw = enc.decrypt_metadata_scalar(row[8]) if row[8] else None
                    relationships.append({
                        "relationship_id": row[0],
                        "source_node_id": row[1],
                        "target_node_id": row[2],
                        "type": rel_type,
                        "properties": json.loads(rel_props_raw) if rel_props_raw else {},
                        "source_node": {"node_id": row[1], "label": src_label, "properties": json.loads(src_props_raw) if src_props_raw else {}},
                        "target_node": {"node_id": row[2], "label": tgt_label, "properties": json.loads(tgt_props_raw) if tgt_props_raw else {}}
                    })
                return relationships
            except sqlite3.Error as e:
                raise GraphDBError(f"Error fetching all relationships: {e}") from e

    def update_node(self, node_id: int, label: Optional[str] = None, properties: Optional[Dict[str, Any]] = None) -> bool:
        if label is None and properties is None: return True
        with self.store._instance_lock, self.store._optional_file_lock_context(f"update_node: {node_id}"):
            try:
                self.conn.execute("BEGIN")
                current = db.get_node_details_db(self.conn, node_id)
                if not current: raise NodeNotFoundError(f"Node {node_id} not found.")

                if label is not None and label != current["label"]:
                    db.update_graph_node_label_db(self.conn, node_id, label)

                if properties is not None:
                    if "other_identifiers" not in properties and "other_identifiers" in current["properties"]:
                        properties["other_identifiers"] = current["properties"]["other_identifiers"]
                    db.update_graph_node_properties_db(self.conn, node_id, properties, "overwrite_all")

                updated_label = label or current['label']
                updated_props = properties if properties is not None else current['properties']
                self._vectorize_and_store_node_update(node_id, updated_label, updated_props)
                self.conn.commit()
                return True
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise GraphError(f"Error updating node {node_id}: {e}") from e

    def delete_node(self, node_id: int) -> bool:
        with self.store._instance_lock, self.store._optional_file_lock_context(f"delete_node: {node_id}"):
            try:
                self.conn.execute("BEGIN")
                deleted_count = db.delete_graph_node_and_relationships_db(self.conn, node_id)
                if deleted_count == 0:
                    self.conn.rollback()
                    raise NodeNotFoundError(f"Node with ID {node_id} not found for deletion.")
                self.conn.commit()
                return True
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise GraphError(f"Error deleting node {node_id}: {e}") from e

    def add_relationship(self, source_node_id: int, target_node_id: int, rel_type: str, properties: Optional[Dict[str, Any]] = None) -> int:
        with self.store._instance_lock, self.store._optional_file_lock_context("add_relationship"):
            try:
                self.conn.execute("BEGIN")
                props_json = json.dumps(properties or {})
                enc = self.store.encryptor
                if enc.is_enabled:
                    rel_type_stored = enc.encrypt_metadata_scalar(rel_type)
                    props_stored = enc.encrypt_metadata_scalar(props_json)
                else:
                    rel_type_stored = rel_type
                    props_stored = props_json
                rel_id = db.add_graph_relationship(self.conn, source_node_id, target_node_id, rel_type_stored, props_stored)
                self.conn.commit()
                return rel_id
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise GraphError(f"Error adding relationship: {e}") from e

    def delete_relationship(self, relationship_id: int) -> bool:
        with self.store._instance_lock, self.store._optional_file_lock_context(f"delete_relationship: {relationship_id}"):
            try:
                self.conn.execute("BEGIN")
                deleted_count = db.delete_graph_relationship_db(self.conn, relationship_id)
                if deleted_count == 0:
                    self.conn.rollback()
                    raise RelationshipNotFoundError(f"Relationship {relationship_id} not found for deletion.")
                self.conn.commit()
                return True
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise GraphError(f"Error deleting relationship {relationship_id}: {e}") from e

    def get_relationship(self, relationship_id: int) -> Optional[Dict[str, Any]]:
        with self.store._instance_lock:
            try:
                cursor = self.conn.execute(
                    "SELECT relationship_id, source_node_id, target_node_id, relationship_type, relationship_properties FROM graph_relationships WHERE relationship_id = ?",
                    (relationship_id,)
                )
                row = cursor.fetchone()
                if not row: return None
                rel_id, src, tgt, rel_type, props_json = row
                return {
                    "relationship_id": rel_id, "source_node_id": src, "target_node_id": tgt,
                    "type": rel_type, "properties": json.loads(props_json) if props_json else {}
                }
            except Exception as e:
                raise GraphDBError(f"Error fetching relationship {relationship_id}: {e}") from e

    def update_relationship(self, relationship_id: int, rel_type: Optional[str] = None, properties: Optional[Dict[str, Any]] = None) -> bool:
        if rel_type is None and properties is None: return True
        with self.store._instance_lock, self.store._optional_file_lock_context(f"update_relationship: {relationship_id}"):
            try:
                self.conn.execute("BEGIN")
                current = self.get_relationship(relationship_id)
                if not current: raise RelationshipNotFoundError(f"Relationship {relationship_id} not found.")

                new_type = rel_type if rel_type is not None else current["type"]
                new_props = properties if properties is not None else current["properties"]

                self.conn.execute(
                    "UPDATE graph_relationships SET relationship_type = ?, relationship_properties = ? WHERE relationship_id = ?",
                    (new_type, json.dumps(new_props), relationship_id)
                )
                self.conn.commit()
                return True
            except Exception as e:
                if self.conn.in_transaction: self.conn.rollback()
                raise GraphError(f"Error updating relationship {relationship_id}: {e}") from e

    def get_nodes_by_label(self, label: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self.store._instance_lock:
            try:
                return db.get_nodes_by_label_db(self.conn, label, limit)
            except (sqlite3.Error, json.JSONDecodeError) as e: raise GraphDBError(f"DB error finding nodes by label '{label}': {e}") from e

    def find_neighbors(self, node_id: int, relationship_type: Optional[str] = None, direction: str = "any", limit: int = 50) -> List[Dict[str, Any]]:
        if direction not in ["outgoing", "incoming", "any"]: raise ValueError("Invalid direction.")
        with self.store._instance_lock:
            relationships = db.get_relationships_for_node_db(self.conn, node_id, relationship_type, direction, limit)
            neighbor_nodes: List[Dict[str, Any]] = []
            seen_ids: Set[int] = set()
            for rel in relationships:
                node_data: Optional[Dict[str, Any]] = None
                if direction == "any":
                    node_data = rel.get("target_node") if rel.get("source_node_id") == node_id else rel.get("source_node")
                elif direction == "outgoing":
                    node_data = rel.get("target_node")
                elif direction == "incoming":
                    node_data = rel.get("source_node")

                if node_data and node_data.get("node_id") not in seen_ids:
                    neighbor_nodes.append(node_data)
                    seen_ids.add(node_data["node_id"])
            return neighbor_nodes[:limit]