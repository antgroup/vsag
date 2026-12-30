# Copyright 2024-present the vsag project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LangChain ``VectorStore`` adapter backed by :class:`pyvsag.Index`.

String IDs are mapped to VSAG ``int64`` IDs; text and metadata stay in Python.
Only dense ``float32`` embeddings and synchronous operations are supported
(LangChain's async methods fall back to a thread pool).

Scores are VSAG's raw distances, sorted ascending: ``l2`` is squared L2, ``ip``
is ``1 - dot``, and ``cosine`` is ``1 - cosine_similarity``.

Example::

    store = VSAGVectorStore.from_texts(["alpha", "beta"], embedding)
    store.similarity_search("alpha", k=1)[0].page_content
"""

import copy
import json
import logging
import threading
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised via subprocess test
    raise ImportError(
        "pyvsag.langchain requires numpy. Install it with:\n"
        '    pip install "pyvsag[langchain]"'
    ) from exc

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import VectorStore
except ImportError as exc:  # pragma: no cover - exercised via subprocess test
    if exc.name is not None and not exc.name.startswith("langchain_core"):
        raise
    raise ImportError(
        "pyvsag.langchain requires langchain-core. Install it with:\n"
        '    pip install "pyvsag[langchain]"'
    ) from exc

import pyvsag

__all__ = ["VSAGVectorStore"]

logger = logging.getLogger(__name__)

_HGRAPH = "hgraph"
_LAZY_HGRAPH = "lazy_hgraph"
_SUPPORTED_INDEX_TYPES = frozenset({_HGRAPH, _LAZY_HGRAPH, "ivf", "brute_force"})
_IN_MEMORY_IO_TYPES = frozenset({"memory_io", "block_memory_io"})
_IO_PARAM_KEYS = frozenset({"io_params", "supplement_io_params", "rerank_io", "term_io"})
_METRICS = frozenset({"l2", "ip", "cosine"})
_DEFAULT_EF_SEARCH = 100

_Json = Union[str, Mapping[str, Any]]


class VSAGVectorStore(VectorStore):
    """A LangChain ``VectorStore`` backed by ``pyvsag.Index``.

    Args:
        embedding: LangChain embeddings used for documents and queries.
        index_type: VSAG index name, for example ``"hgraph"``, ``"ivf"`` or
            ``"brute_force"``.
        metric_type: One of ``"l2"``, ``"ip"`` or ``"cosine"``.
        index_param: VSAG ``index_param`` object, as a mapping or JSON object
            string. Defaults to VSAG's own defaults for ``index_type``.
        search_params: Default VSAG search parameters used by
            ``Index.knn_search``, as a mapping or JSON object string. Required
            for index types whose search parameters cannot be inferred
            (``ivf``, ...). HGraph and BruteForce have defaults.

    Notes:
        The index is created on the first non-empty :meth:`add_texts` and must
        use in-memory storage (``memory_io`` or ``block_memory_io``). VSAG
        removal is tombstone based and deletes do not compact (failed writes
        rebuild from committed vectors in memory); HGraph and LazyHGraph
        enable removal with ``support_remove``. Searches and mutations
        are serialized so vectors and document mappings stay consistent.
        Document mappings are not persisted.

        Search methods accept ``search_params`` and ``ef_search``; unknown
        keyword arguments are ignored for LangChain compatibility. Metadata
        filters, MMR options and score thresholds raise ``NotImplementedError``.
    """

    def __init__(
            self,
            embedding: Embeddings,
            *,
            index_type: str = "hgraph",
            metric_type: str = "l2",
            index_param: Optional[_Json] = None,
            search_params: Optional[_Json] = None,
    ) -> None:
        if not callable(getattr(embedding, "embed_documents", None)) or not callable(
                getattr(embedding, "embed_query", None)
        ):
            raise TypeError(
                "embedding must implement embed_documents() and embed_query()"
            )
        if not isinstance(index_type, str) or not index_type:
            raise ValueError("index_type must be a non-empty string")
        index_type = index_type.lower()
        if index_type == "pyramid":
            raise ValueError("pyramid requires path metadata unavailable in the Python bindings")
        if index_type not in _SUPPORTED_INDEX_TYPES:
            raise ValueError(
                f"unsupported index_type {index_type!r}; "
                f"expected one of {sorted(_SUPPORTED_INDEX_TYPES)}"
            )
        if metric_type not in _METRICS:
            raise ValueError(
                f"unsupported metric_type {metric_type!r}; expected one of {sorted(_METRICS)}"
            )

        index_param = (
            _coerce_json_object(index_param, "index_param")
            if index_param is not None
            else {}
        )
        _validate_in_memory_index_param(index_param)
        search_params = (
            _coerce_json_object(search_params, "search_params")
            if search_params is not None
            else None
        )
        if search_params is not None:
            _validate_search_param_mapping(search_params)
        if index_type == _HGRAPH:
            _ensure_support_remove(index_param, _HGRAPH)
        elif index_type == _LAZY_HGRAPH:
            if "transition_threshold" in index_param:
                index_param["transition_threshold"] = _validate_positive_int(
                    index_param["transition_threshold"], "transition_threshold"
                )
            if "support_remove" in index_param and index_param["support_remove"] is not True:
                raise ValueError(
                    "lazy_hgraph indexes require support_remove=true; "
                    "delete() and upsert rely on it"
                )
            index_param.pop("support_remove", None)
            raw_hgraph = index_param.get(_HGRAPH)
            if raw_hgraph is None:
                hgraph_param: Dict[str, Any] = {}
            elif isinstance(raw_hgraph, Mapping):
                hgraph_param = copy.deepcopy(dict(raw_hgraph))
            else:
                raise ValueError('index_param["hgraph"] must be an object')
            _ensure_support_remove(hgraph_param, _LAZY_HGRAPH)
            index_param[_HGRAPH] = hgraph_param
        _validate_required_search_params(index_type, search_params)

        self._embedding = embedding
        self._index_type = index_type
        self._is_hgraph = index_type in (_HGRAPH, _LAZY_HGRAPH)
        self._metric_type = metric_type
        self._index_param = index_param
        self._search_params = search_params
        self._index: Optional[pyvsag.Index] = None
        self._fallback_index: Optional[pyvsag.Index] = None
        self._dim: Optional[int] = None
        self._max_committed_count = 0
        self._documents: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        self._vectors: Dict[str, np.ndarray] = {}
        self._id_to_int: Dict[str, int] = {}
        self._int_to_id: Dict[int, str] = {}
        self._next_int_id = 0
        self._hgraph_slots = 0
        self._lazy_promoted = False
        self._needs_rebuild = False
        self._pending_removals: Set[int] = set()
        self._lock = threading.RLock()

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    @property
    def index(self) -> Optional[pyvsag.Index]:
        """The underlying VSAG index, or ``None`` before the first insert.

        Exposed for advanced use such as ``index.save()``. Document text,
        metadata and ID mappings are not persisted with the index.

        Raises:
            RuntimeError: If documents are stored but the primary native index
                has not yet been rebuilt after a failed native mutation.
        """
        with self._lock:
            if self._needs_rebuild and self._fallback_index is None:
                self._recover_partial_reservation()
            if self._documents and self._index is None:
                raise RuntimeError(
                    "VSAG index recovery failed after a partial native mutation"
                )
            return self._index

    def get_by_ids(self, ids: Sequence[str]) -> List[Document]:
        """Return documents for ``ids`` in input order, skipping missing IDs.

        Args:
            ids: LangChain document IDs.

        Returns:
            Documents with their ``id`` field set to the stored string ID.
        """
        documents: List[Document] = []
        with self._lock:
            for raw_id in ids:
                doc_id = str(raw_id)
                stored = self._documents.get(doc_id)
                if stored is None:
                    continue
                text, metadata = stored
                documents.append(
                    Document(id=doc_id, page_content=text, metadata=dict(metadata))
                )
        return documents

    @classmethod
    def from_texts(
            cls,
            texts: Iterable[str],
            embedding: Embeddings,
            metadatas: Optional[List[Dict[str, Any]]] = None,
            *,
            ids: Optional[List[str]] = None,
            **kwargs: Any,
    ) -> "VSAGVectorStore":
        """Create a store from texts.

        Args:
            ids: Missing values are generated with ``uuid4()``.
            **kwargs: ``VSAGVectorStore`` constructor arguments.
        """
        store = cls(embedding, **kwargs)
        store.add_texts(texts, metadatas=metadatas, ids=ids)
        return store

    def add_texts(
            self,
            texts: Iterable[str],
            metadatas: Optional[List[Dict[str, Any]]] = None,
            *,
            ids: Optional[List[str]] = None,
            **kwargs: Any,
    ) -> List[str]:
        """Embed and add texts, returning their string IDs.

        Upserts add new vectors before removing old ones. Failed removals keep
        the old documents; other documents in the batch may already be updated.

        Args:
            texts: Texts to embed and add.
            metadatas: Optional mappings (or None), one per text.
            ids: Optional string IDs, one per text. Missing values are generated.
            **kwargs: Ignored for LangChain compatibility.

        Returns:
            Document IDs in input order.

        Raises:
            ValueError: If lengths differ, IDs repeat within the batch, or the
                embeddings do not match the index.
            TypeError: If a metadata entry is neither a mapping nor None.
            RuntimeError: If VSAG fails to insert a vector or refuses to remove
                an old vector during upsert.
        """
        if kwargs:
            logger.debug("ignoring unsupported add_texts options: %s", sorted(kwargs))
        text_list = [str(text) for text in texts]
        if metadatas is not None and len(metadatas) != len(text_list):
            raise ValueError("metadatas length must match texts length")
        if ids is not None and len(ids) != len(text_list):
            raise ValueError("ids length must match texts length")
        if not text_list:
            return []

        document_ids = _normalize_ids(ids, len(text_list))
        metadata_list = []
        for i in range(len(text_list)):
            metadata = metadatas[i] if metadatas is not None else None
            if metadata is not None and not isinstance(metadata, Mapping):
                raise TypeError(
                    f"metadatas[{i}] must be a Mapping, got {type(metadata).__name__}"
                )
            metadata_list.append(dict(metadata) if metadata is not None else {})
        vectors = self._embed_documents(text_list)

        with self._lock:
            if self._dim is not None and vectors.shape[1] != self._dim:
                raise ValueError(
                    f"embedding dimension {vectors.shape[1]} does not match "
                    f"index dimension {self._dim}"
                )
            if self._needs_rebuild:
                merged_total = len(set(self._documents) | set(document_ids))
                self._check_hgraph_capacity(merged_total, from_scratch=True)
            else:
                self._check_hgraph_capacity(len(document_ids))
            owned_vectors = [vectors[i].copy() for i in range(len(document_ids))]
            entries = list(zip(text_list, metadata_list))
            old_id_arrays = {
                doc_id: np.asarray([self._id_to_int[doc_id]], dtype=np.int64)
                for doc_id in document_ids
                if doc_id in self._id_to_int
            }

            new_int_ids = list(
                range(self._next_int_id, self._next_int_id + len(document_ids))
            )
            # Failed writes may insert vectors, so reserve IDs before writing.
            self._next_int_id += len(document_ids)
            int_array = np.asarray(new_int_ids, dtype=np.int64)

            if self._needs_rebuild:
                merged_docs = dict(self._documents)
                merged_vecs = dict(self._vectors)
                merged_id_to_int = dict(self._id_to_int)
                merged_int_to_id = dict(self._int_to_id)
                for doc_id, int_id, entry, owned_vec in zip(
                        document_ids, new_int_ids, entries, owned_vectors
                ):
                    old_int_id = merged_id_to_int.get(doc_id)
                    if old_int_id is not None:
                        merged_int_to_id.pop(old_int_id, None)
                    merged_docs[doc_id] = entry
                    merged_vecs[doc_id] = owned_vec
                    merged_id_to_int[doc_id] = int_id
                    merged_int_to_id[int_id] = doc_id
                primary, fallback = self._build_collection_index(
                    merged_id_to_int,
                    merged_vecs,
                    allow_flat_fallback=True,
                    new_id_map=dict(zip(new_int_ids, document_ids)),
                )
                self._documents = merged_docs
                self._vectors = merged_vecs
                self._id_to_int = merged_id_to_int
                self._int_to_id = merged_int_to_id
                self._index = primary
                self._fallback_index = fallback
                self._needs_rebuild = primary is None
                self._max_committed_count = max(
                    self._max_committed_count, len(merged_docs)
                )
                self._pending_removals.clear()
                if primary is not None:
                    self._record_hgraph_slots(len(merged_docs), is_build=True)
                else:
                    self._hgraph_slots = 0
                    self._lazy_promoted = False
                return document_ids

            failed_ids = []
            try:
                if self._index is None:
                    new_docs = dict(zip(document_ids, entries))
                    new_vecs = dict(zip(document_ids, owned_vectors))
                    new_id_to_int = dict(zip(document_ids, new_int_ids))
                    new_int_to_id = dict(zip(new_int_ids, document_ids))
                    index = pyvsag.Index(
                        self._index_type, self._build_params(int(vectors.shape[1]))
                    )
                    rejected = set(
                        index.build(
                            vectors, int_array, len(document_ids), vectors.shape[1]
                        )
                        or ()
                    )
                    if rejected:
                        rejected_docs = [
                            doc_id
                            for doc_id, int_id in zip(document_ids, new_int_ids)
                            if int_id in rejected
                        ]
                        raise RuntimeError(
                            "VSAG could not insert vectors for IDs: "
                            f"{rejected_docs or sorted(rejected)!r}"
                        )
                    self._documents = new_docs
                    self._vectors = new_vecs
                    self._id_to_int = new_id_to_int
                    self._int_to_id = new_int_to_id
                    self._index = index
                    self._fallback_index = None
                    self._dim = int(vectors.shape[1])
                    self._max_committed_count = len(document_ids)
                    self._needs_rebuild = False
                    self._record_hgraph_slots(len(document_ids), is_build=True)
                else:
                    try:
                        raw_rejected = self._index.add(
                            vectors, int_array, len(document_ids), int(vectors.shape[1])
                        )
                    except BaseException:
                        self._invalidate_and_recover()
                        raise
                    rejected = set(raw_rejected or ())
                    if rejected:
                        self._invalidate_and_recover()
                        rejected_docs = [
                            doc_id
                            for doc_id, int_id in zip(document_ids, new_int_ids)
                            if int_id in rejected
                        ]
                        raise RuntimeError(
                            "VSAG could not insert vectors for IDs: "
                            f"{rejected_docs or sorted(rejected)!r}"
                        )
                    self._record_hgraph_slots(len(new_int_ids), is_build=False)
                    # Stage published IDs until upsert old-vector cleanup completes.
                    self._pending_removals.update(new_int_ids)
                    for doc_id, int_id, entry, owned_vec in zip(
                            document_ids, new_int_ids, entries, owned_vectors
                    ):
                        old_int_id = self._id_to_int.get(doc_id)
                        if old_int_id is not None:
                            # Insert the new reverse key before removing the old vector
                            # so post-remove updates only overwrite existing dict keys.
                            self._int_to_id[int_id] = doc_id
                            try:
                                removed = self._index.remove(old_id_arrays[doc_id])
                            except BaseException:
                                self._int_to_id.pop(int_id, None)
                                self._invalidate_and_recover()
                                raise
                            if removed != 1:
                                self._int_to_id.pop(int_id, None)
                                failed_ids.append(doc_id)
                                continue
                            self._int_to_id.pop(old_int_id, None)
                            self._documents[doc_id] = entry
                            self._vectors[doc_id] = owned_vec
                            self._id_to_int[doc_id] = int_id
                            self._pending_removals.discard(int_id)
                        else:
                            try:
                                self._documents[doc_id] = entry
                                self._vectors[doc_id] = owned_vec
                                self._id_to_int[doc_id] = int_id
                                self._int_to_id[int_id] = doc_id
                            except BaseException:
                                self._documents.pop(doc_id, None)
                                self._vectors.pop(doc_id, None)
                                self._id_to_int.pop(doc_id, None)
                                self._int_to_id.pop(int_id, None)
                                raise
                            self._pending_removals.discard(int_id)
            finally:
                self._max_committed_count = max(
                    self._max_committed_count, len(self._documents)
                )
                self._cleanup_pending_removals()
            if failed_ids:
                raise RuntimeError(f"VSAG could not remove old vectors for IDs: {failed_ids!r}")

        return document_ids

    def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> bool:
        """Delete documents by ID.

        Unknown IDs are ignored; ``ids=None`` deletes all documents. Failed
        removals keep their documents for retry; successful deletions remain.

        Args:
            ids: Document IDs to delete, or ``None`` to delete all.
            **kwargs: Ignored when ``ids`` is provided, except filter selectors
                (``filter``, ``where``, ``where_document``, ``expr``) which
                raise ``NotImplementedError``. Rejected when ``ids`` is ``None``.

        Returns:
            ``True`` on success, including no-op deletes of unknown IDs.

        Raises:
            NotImplementedError: If a filter selector is passed.
            TypeError: If ``ids`` is ``None`` and unexpected keyword arguments
                are passed.
            RuntimeError: If VSAG refuses to remove any requested vector.
        """
        for selector in ("filter", "where", "where_document", "expr"):
            if kwargs.get(selector) is not None:
                raise NotImplementedError(
                    f"{selector} filtering is not supported by VSAGVectorStore"
                )
        ignored = set(kwargs) - {"filter", "where", "where_document", "expr"}
        if ids is None and ignored:
            raise TypeError(
                "delete() without ids does not accept keyword arguments: "
                f"{sorted(ignored)!r}"
            )
        if ignored:
            logger.debug("ignoring unsupported delete options: %s", sorted(ignored))
        with self._lock:
            target_ids = (
                list(self._documents)
                if ids is None
                else list(dict.fromkeys(str(i) for i in ids))
            )
            known_ids = [doc_id for doc_id in target_ids if doc_id in self._id_to_int]
            if not known_ids:
                return True
            if self._needs_rebuild:
                remaining_docs = dict(self._documents)
                remaining_vecs = dict(self._vectors)
                remaining_id_to_int = dict(self._id_to_int)
                remaining_int_to_id = dict(self._int_to_id)
                for doc_id in known_ids:
                    int_id = remaining_id_to_int.pop(doc_id)
                    remaining_int_to_id.pop(int_id, None)
                    remaining_docs.pop(doc_id, None)
                    remaining_vecs.pop(doc_id, None)
                if not remaining_docs:
                    self._documents.clear()
                    self._vectors.clear()
                    self._id_to_int.clear()
                    self._int_to_id.clear()
                    self._index = None
                    self._fallback_index = None
                    self._max_committed_count = 0
                    self._hgraph_slots = 0
                    self._lazy_promoted = False
                    self._needs_rebuild = False
                    self._pending_removals.clear()
                    return True
                primary, fallback = self._build_collection_index(
                    remaining_id_to_int,
                    remaining_vecs,
                    allow_flat_fallback=True,
                )
                self._documents = remaining_docs
                self._vectors = remaining_vecs
                self._id_to_int = remaining_id_to_int
                self._int_to_id = remaining_int_to_id
                self._index = primary
                self._fallback_index = fallback
                self._needs_rebuild = primary is None
                self._pending_removals.clear()
                if primary is not None:
                    self._record_hgraph_slots(len(remaining_docs), is_build=True)
                else:
                    self._hgraph_slots = 0
                    self._lazy_promoted = False
                return True

            failed_ids = []
            for doc_id in known_ids:
                int_id = self._id_to_int[doc_id]
                try:
                    removed = self._index.remove(np.asarray([int_id], dtype=np.int64))
                except BaseException:
                    self._invalidate_and_recover()
                    raise
                if removed != 1:
                    failed_ids.append(doc_id)
                    continue
                self._id_to_int.pop(doc_id)
                self._int_to_id.pop(int_id, None)
                self._documents.pop(doc_id, None)
                self._vectors.pop(doc_id, None)
            self._cleanup_pending_removals()
            if failed_ids:
                raise RuntimeError(f"VSAG could not remove vectors for IDs: {failed_ids!r}")
        return True

    def _cleanup_pending_removals(self) -> None:
        """Retry unpublished vectors; retain failures without masking write errors."""
        if self._index is None:
            return
        for int_id in list(self._pending_removals):
            try:
                if (self._index.remove(np.asarray([int_id], dtype=np.int64)) == 1
                        or not self._index.check_id_exist(int_id)):
                    self._pending_removals.remove(int_id)
                else:
                    logger.warning("VSAG could not clean up staged vector ID %d", int_id)
            except Exception:
                logger.warning(
                    "VSAG failed to clean up staged vector ID %d", int_id, exc_info=True
                )
                self._invalidate_and_recover()
                return

    def _hgraph_config(self) -> Optional[Mapping[str, Any]]:
        if self._index_type == _HGRAPH:
            return self._index_param
        if self._index_type == _LAZY_HGRAPH:
            nested = self._index_param.get(_HGRAPH)
            return nested if isinstance(nested, Mapping) else None
        return None

    def _lazy_transition_threshold(self) -> int:
        return _validate_positive_int(
            self._index_param.get("transition_threshold", 1000),
            "transition_threshold",
        )

    def _record_hgraph_slots(self, batch_len: int, *, is_build: bool) -> None:
        if self._index_type == _HGRAPH:
            self._hgraph_slots = batch_len if is_build else self._hgraph_slots + batch_len
        elif self._index_type == _LAZY_HGRAPH:
            threshold = self._lazy_transition_threshold()
            if self._lazy_promoted and not is_build:
                self._hgraph_slots += batch_len
            else:
                active = (
                    batch_len
                    if is_build
                    else len(self._documents) + len(self._pending_removals) + batch_len
                )
                if active > threshold:
                    self._lazy_promoted = True
                    self._hgraph_slots = active
                elif is_build:
                    self._lazy_promoted = False
                    self._hgraph_slots = 0

    def _check_hgraph_capacity(
            self, batch_len: int, *, from_scratch: bool = False
    ) -> None:
        cfg = self._hgraph_config()
        if cfg is None or batch_len <= 0:
            return
        graph_cfg = cfg.get("graph") if isinstance(cfg.get("graph"), Mapping) else {}
        rfb = _validate_int_range(
            cfg.get("remove_flag_bit", graph_cfg.get("remove_flag_bit", 8)),
            "remove_flag_bit",
            2,
            31,
        )
        if "remove_flag_bit" in graph_cfg:
            rfb = max(
                rfb,
                _validate_int_range(
                    graph_cfg["remove_flag_bit"], "remove_flag_bit", 2, 31
                ),
            )
        ricb = _validate_int_range(
            cfg.get("resize_increase_count_bit", 10),
            "resize_increase_count_bit",
            1,
            31,
        )
        init_cap = _validate_int_range(
            graph_cfg.get("init_max_capacity", 100),
            "init_max_capacity",
            0,
            (1 << 32) - 1,
        )

        if self._index_type == _LAZY_HGRAPH and (from_scratch or not self._lazy_promoted):
            threshold = self._lazy_transition_threshold()
            active = (
                0
                if from_scratch
                else len(self._documents) + len(self._pending_removals)
            )
            if active + batch_len <= threshold:
                return
            target_slots = active + batch_len
        else:
            target_slots = batch_len if from_scratch else self._hgraph_slots + batch_len

        step = 1 << ricb
        remove_flag_mask = (1 << (32 - rfb)) - 1
        target_cap = ((max(target_slots, init_cap, 1) + step - 1) // step) * step
        if target_slots > remove_flag_mask or target_cap > remove_flag_mask:
            raise RuntimeError(
                f"HGraph capacity {max(target_slots, target_cap)} exceeds "
                f"remove_flag_bit limit ({remove_flag_mask})"
            )

    def _flat_build_params(self, dim: int) -> str:
        return json.dumps(
            {
                "dtype": "float32",
                "metric_type": self._metric_type,
                "dim": dim,
            }
        )

    def _build_collection_index(
            self,
            id_to_int: Mapping[str, int],
            vectors_by_doc: Mapping[str, np.ndarray],
            *,
            allow_flat_fallback: bool,
            new_id_map: Optional[Mapping[int, str]] = None,
    ) -> Tuple[Optional[pyvsag.Index], Optional[pyvsag.Index]]:
        assert self._dim is not None
        items = sorted(id_to_int.items(), key=lambda pair: pair[1])
        committed_ids = np.asarray([int_id for _, int_id in items], dtype=np.int64)
        committed_vecs = np.ascontiguousarray(
            np.vstack([vectors_by_doc[doc_id] for doc_id, _ in items]),
            dtype=np.float32,
        )
        try:
            primary = pyvsag.Index(self._index_type, self._build_params(self._dim))
            rejected = set(
                primary.build(committed_vecs, committed_ids, len(items), self._dim)
                or ()
            )
            if rejected:
                if new_id_map:
                    rejected_docs = [
                        new_id_map[int_id]
                        for int_id in sorted(rejected)
                        if int_id in new_id_map
                    ]
                    raise _RejectedBuildError(
                        "VSAG could not insert vectors for IDs: "
                        f"{rejected_docs or sorted(rejected)!r}"
                    )
                raise _RejectedBuildError(
                    f"VSAG failed to rebuild committed index; rejected IDs: {sorted(rejected)!r}"
                )
            return primary, None
        except _RejectedBuildError as exc:
            raise RuntimeError(str(exc)) from None
        except MemoryError:
            raise
        except Exception:
            # Only fall back to brute_force when shrinking below peak size makes
            # training impossible; failures at or above peak size fail fast.
            if (
                    not allow_flat_fallback
                    or self._index_type == "brute_force"
                    or len(items) >= self._max_committed_count
            ):
                raise
            logger.warning(
                "VSAG native index build failed; serving from brute_force fallback",
                exc_info=True,
            )
            fallback = pyvsag.Index("brute_force", self._flat_build_params(self._dim))
            rejected = set(
                fallback.build(committed_vecs, committed_ids, len(items), self._dim)
                or ()
            )
            if rejected:
                raise RuntimeError(
                    "VSAG failed to build flat recovery index; "
                    f"rejected IDs: {sorted(rejected)!r}"
                )
            return None, fallback

    def _invalidate_and_recover(self) -> bool:
        """Drop damaged native state and rebuild from committed vectors."""
        self._index = None
        self._fallback_index = None
        self._pending_removals.clear()
        self._hgraph_slots = 0
        self._lazy_promoted = False
        self._needs_rebuild = bool(self._documents)
        return self._recover_partial_reservation()

    def _ensure_clean_index(self) -> None:
        if (
                self._needs_rebuild
                and self._fallback_index is None
                and not self._recover_partial_reservation()
        ):
            raise RuntimeError(
                "VSAG index recovery failed after a partial native mutation"
            )

    def _recover_partial_reservation(self) -> bool:
        """Rebuild from committed vectors when a native mutation fails mid-flight."""
        try:
            if not self._documents:
                self._index = None
                self._fallback_index = None
                self._max_committed_count = 0
                self._hgraph_slots = 0
                self._lazy_promoted = False
                self._needs_rebuild = False
                self._pending_removals.clear()
                return True
            primary, fallback = self._build_collection_index(
                self._id_to_int,
                self._vectors,
                allow_flat_fallback=True,
            )
            self._index = primary
            self._fallback_index = fallback
            self._needs_rebuild = primary is None
            self._pending_removals.clear()
            if primary is not None:
                self._record_hgraph_slots(len(self._id_to_int), is_build=True)
            else:
                self._hgraph_slots = 0
                self._lazy_promoted = False
            return True
        except Exception:
            self._index = None
            self._fallback_index = None
            self._pending_removals.clear()
            self._hgraph_slots = 0
            self._lazy_promoted = False
            self._needs_rebuild = bool(self._documents)
            logger.warning(
                "VSAG failed to rebuild index after partial native mutation",
                exc_info=True,
            )
            return False

    def similarity_search(
            self, query: str, k: int = 4, **kwargs: Any
    ) -> List[Document]:
        """Return the ``k`` documents most similar to ``query``."""
        return [
            document
            for document, _ in self.similarity_search_with_score(query, k, **kwargs)
        ]

    def similarity_search_with_score(
            self, query: str, k: int = 4, **kwargs: Any
    ) -> List[Tuple[Document, float]]:
        """Return ``(document, distance)`` pairs for ``query``.

        Distances are VSAG's raw values: squared L2 for ``l2``, ``1 - dot`` for
        ``ip``, and ``1 - cosine_similarity`` for ``cosine``. Smaller is better;
        pairs are sorted by ascending distance.
        """
        k = _validate_positive_int(k, "k")
        self._validate_search_options(kwargs)
        if not self._documents:
            return []
        return self._search(self._embed_query(query), k, **kwargs)

    def similarity_search_by_vector(
            self, embedding: Sequence[float], k: int = 4, **kwargs: Any
    ) -> List[Document]:
        """Return the ``k`` documents most similar to a dense query vector."""
        return [
            document
            for document, _ in self.similarity_search_with_score_by_vector(
                embedding, k, **kwargs
            )
        ]

    def similarity_search_with_score_by_vector(
            self, embedding: Sequence[float], k: int = 4, **kwargs: Any
    ) -> List[Tuple[Document, float]]:
        """Return ``(document, distance)`` pairs for a dense query vector.

        See :meth:`similarity_search_with_score` for distance semantics.
        ``filter``, ``where_document``, ``score_threshold``, ``fetch_k`` and
        ``lambda_mult`` are unsupported, as are search types other than
        ``similarity``; these raise ``NotImplementedError``.
        """
        k = _validate_positive_int(k, "k")
        self._validate_search_options(kwargs)
        if not self._documents:
            return []
        return self._search(self._as_vector(embedding), k, **kwargs)

    def _search(
            self, vector: np.ndarray, k: int, **kwargs: Any
    ) -> List[Tuple[Document, float]]:
        with self._lock:
            if not self._documents:
                return []
            self._ensure_clean_index()
            if self._dim is not None and vector.shape[0] != self._dim:
                raise ValueError(
                    f"embedding dimension {vector.shape[0]} does not match "
                    f"index dimension {self._dim}"
                )
            using_fallback = self._index is None
            index = self._fallback_index if using_fallback else self._index
            target = min(k, len(self._documents))
            if index is None or target == 0:
                return []
            limit = target
            ceiling = max(index.get_num_elements(), len(self._documents) + len(self._pending_removals))
            while True:
                parameters = self._resolve_search_params(limit, kwargs)
                native_params = "{}" if using_fallback else parameters
                vsag_ids, distances = index.knn_search(vector, limit, native_params)
                results: List[Tuple[Document, float]] = []
                seen: Set[str] = set()
                for vsag_id, distance in zip(vsag_ids.tolist(), distances.tolist()):
                    int_id = int(vsag_id)
                    doc_id = self._int_to_id.get(int_id)
                    if doc_id is None or doc_id in seen:
                        continue
                    if self._id_to_int.get(doc_id) != int_id:
                        continue
                    stored = self._documents.get(doc_id)
                    if stored is None:
                        continue
                    text, metadata = stored
                    seen.add(doc_id)
                    results.append(
                        (
                            Document(id=doc_id, page_content=text, metadata=dict(metadata)),
                            float(distance),
                        )
                    )
                    if len(results) == target:
                        return results
                if len(vsag_ids) < limit or np.any(vsag_ids == -1) or limit >= ceiling:
                    return results
                limit = min(ceiling, limit * 2)

    def _build_params(self, dim: int) -> str:
        parameters: Dict[str, Any] = {
            "dtype": "float32",
            "metric_type": self._metric_type,
            "dim": dim,
        }
        if self._index_param:
            parameters["index_param"] = dict(self._index_param)
        return json.dumps(parameters)

    def _embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(
            self._embedding.embed_documents(list(texts)), dtype=np.float32
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("embed_documents() must return one vector per text")
        if vectors.shape[1] == 0:
            raise ValueError("embed_documents() must return vectors with dimension > 0")
        vectors = np.ascontiguousarray(vectors)
        _validate_finite(vectors, "embedding")
        return vectors

    def _embed_query(self, query: str) -> np.ndarray:
        return self._as_vector(self._embedding.embed_query(query))

    def _as_vector(self, embedding: Sequence[float]) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim != 1:
            raise ValueError("embedding must be a 1-D dense vector")
        vector = np.ascontiguousarray(vector)
        if self._dim is not None and vector.shape[0] != self._dim:
            raise ValueError(
                f"embedding dimension {vector.shape[0]} does not match "
                f"index dimension {self._dim}"
            )
        _validate_finite(vector, "embedding")
        return vector

    def as_retriever(self, **kwargs: Any) -> Any:
        """Create a similarity retriever; MMR and score thresholds are unsupported."""
        self._validate_search_options(kwargs)
        search_kwargs = kwargs.get("search_kwargs")
        if search_kwargs is not None:
            if not isinstance(search_kwargs, Mapping):
                raise TypeError("search_kwargs must be a mapping")
            self._validate_search_options(dict(search_kwargs))
        return super().as_retriever(**kwargs)

    def _validate_search_options(self, kwargs: Dict[str, Any]) -> None:
        for selector in ("filter", "where", "where_document", "expr"):
            if kwargs.get(selector) is not None:
                raise NotImplementedError(
                    f"{selector} filtering is not supported by VSAGVectorStore"
                )
        if kwargs.get("search_type", "similarity") != "similarity":
            raise NotImplementedError("VSAGVectorStore only supports similarity search")
        for option in ("score_threshold", "threshold", "fetch_k", "lambda_mult"):
            if option in kwargs:
                raise NotImplementedError(f"{option} is not supported by VSAGVectorStore")
        if kwargs.get("search_params") is not None:
            parsed = _coerce_json_object(kwargs["search_params"], "search_params")
            _validate_search_param_mapping(parsed)
            _validate_required_search_params(self._index_type, parsed)

    def _resolve_search_params(self, k: int, kwargs: Dict[str, Any]) -> str:
        ignored = set(kwargs) - {
            "filter",
            "where",
            "where_document",
            "expr",
            "search_params",
            "ef_search",
            "search_type",
        }
        if ignored:
            logger.debug("ignoring unsupported search options: %s", sorted(ignored))

        if kwargs.get("search_params") is not None:
            parameters = _coerce_json_object(
                kwargs["search_params"], "search_params"
            )
        elif self._search_params is not None:
            parameters = copy.deepcopy(self._search_params)
        elif self._is_hgraph:
            parameters = {"hgraph": {"ef_search": max(k, _DEFAULT_EF_SEARCH)}}
        else:
            parameters = {}

        ef_search = kwargs.get("ef_search")
        if self._is_hgraph:
            node = parameters.setdefault("hgraph", {})
            if not isinstance(node, dict):
                raise ValueError('search_params["hgraph"] must be an object')
            if "ef_search" not in node:
                node["ef_search"] = max(k, _DEFAULT_EF_SEARCH)
            if ef_search is not None:
                node["ef_search"] = _validate_positive_int(ef_search, "ef_search")
            # Candidate expansion also needs a larger search budget.
            node["ef_search"] = max(k, _validate_positive_int(node["ef_search"], "ef_search"))
            if "d2_rerank" in node:
                node["d2_rerank"] = max(
                    k, _validate_positive_int(node["d2_rerank"], "d2_rerank")
                )
        elif ef_search is not None:
            raise ValueError("ef_search is only supported for hgraph and lazy_hgraph indexes")

        _validate_search_param_mapping(parameters)
        _validate_required_search_params(self._index_type, parameters)
        return json.dumps(parameters)


class _RejectedBuildError(RuntimeError):
    """Internal marker distinguishing rejected IDs from under-threshold build errors."""


def _coerce_json_object(value: _Json, name: str) -> Dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not valid JSON") from exc
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping or JSON object string")
    return copy.deepcopy(dict(value))


def _normalize_ids(ids: Optional[List[str]], count: int) -> List[str]:
    if ids is None:
        return [str(uuid.uuid4()) for _ in range(count)]
    document_ids = [
        str(raw_id) if raw_id is not None else str(uuid.uuid4()) for raw_id in ids
    ]
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("duplicate document IDs are not allowed in one batch")
    return document_ids


def _validate_positive_int(value: Any, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_int_range(value: Any, name: str, minimum: int, maximum: int) -> int:
    if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, bool)
            or not (minimum <= int(value) <= maximum)
    ):
        raise ValueError(
            f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}"
        )
    return int(value)


def _validate_finite(array: np.ndarray, name: str) -> None:
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")


def _ensure_support_remove(param: Dict[str, Any], label: str) -> None:
    if "support_remove" in param and param["support_remove"] is not True:
        raise ValueError(
            f"{label} indexes require support_remove=true; "
            "delete() and upsert rely on it"
        )
    param["support_remove"] = True


def _validate_in_memory_index_param(param: Any) -> None:
    if isinstance(param, Mapping):
        for raw_key, value in param.items():
            key = str(raw_key)
            if key.endswith("_io_type"):
                if not isinstance(value, str) or value not in _IN_MEMORY_IO_TYPES:
                    raise ValueError(
                        f"{key}={value!r} is not supported; VSAGVectorStore only "
                        "supports in-memory IO (memory_io or block_memory_io)"
                    )
            elif key == "file_path" or key.endswith("_file_path") or key == "io_handle_name":
                raise ValueError(
                    f"{key} is not supported; VSAGVectorStore only supports in-memory storage"
                )
            elif key in _IO_PARAM_KEYS:
                if not isinstance(value, Mapping):
                    raise ValueError(f"{key} must be an object")
                io_type = value.get("type")
                if io_type is not None and (
                        not isinstance(io_type, str) or io_type not in _IN_MEMORY_IO_TYPES
                ):
                    raise ValueError(
                        f"{key}.type={io_type!r} is not supported; VSAGVectorStore only "
                        "supports in-memory IO (memory_io or block_memory_io)"
                    )
                _validate_in_memory_index_param(value)
            elif key == "extra_info_size":
                if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, np.integer))
                        or int(value) != 0
                ):
                    raise ValueError("extra_info_size is not supported by VSAGVectorStore")
            elif key == "use_attribute_filter":
                if value is not False:
                    raise NotImplementedError(
                        "attribute filtering is not supported by VSAGVectorStore"
                    )
            elif key == "remove_flag_bit":
                checked = _validate_int_range(value, "remove_flag_bit", 2, 31)
                if isinstance(param, dict):
                    param[raw_key] = checked
            elif key == "resize_increase_count_bit":
                checked = _validate_int_range(value, "resize_increase_count_bit", 1, 31)
                if isinstance(param, dict):
                    param[raw_key] = checked
            elif key == "init_max_capacity":
                checked = _validate_int_range(
                    value, "init_max_capacity", 0, (1 << 32) - 1
                )
                if isinstance(param, dict):
                    param[raw_key] = checked
            else:
                _validate_in_memory_index_param(value)
    elif isinstance(param, (list, tuple)):
        for item in param:
            _validate_in_memory_index_param(item)


def _validate_required_search_params(
        index_type: str, parameters: Optional[Mapping[str, Any]]
) -> None:
    if index_type in (_HGRAPH, "brute_force"):
        return
    if not parameters:
        raise ValueError(
            f"index_type {index_type!r} requires explicit search_params, for example "
            'search_params={"ivf": {"scan_buckets_count": 16}}'
        )
    if index_type == "ivf":
        ivf = parameters.get("ivf")
        if not isinstance(ivf, Mapping) or "scan_buckets_count" not in ivf:
            raise ValueError(
                'index_type "ivf" requires search_params["ivf"]["scan_buckets_count"]'
            )
        _validate_positive_int(ivf["scan_buckets_count"], "scan_buckets_count")
    elif index_type == _LAZY_HGRAPH:
        hgraph = parameters.get(_HGRAPH)
        if not isinstance(hgraph, Mapping) or not hgraph:
            raise ValueError(
                'index_type "lazy_hgraph" requires non-empty search_params["hgraph"]'
            )


def _validate_search_param_mapping(parameters: Mapping[str, Any]) -> None:
    if "threshold" in parameters:
        raise NotImplementedError(
            "distance threshold filtering is not supported by VSAGVectorStore"
        )
    if (
            "use_extra_info_filter" in parameters
            and parameters["use_extra_info_filter"] is not False
    ):
        raise NotImplementedError(
            "extra_info filtering is not supported by VSAGVectorStore"
        )
    for section_name in (_HGRAPH, "brute_force"):
        section = parameters.get(section_name)
        if (
                isinstance(section, Mapping)
                and "use_extra_info_filter" in section
                and section["use_extra_info_filter"] is not False
        ):
            raise NotImplementedError(
                "extra_info filtering is not supported by VSAGVectorStore"
            )
    ivf = parameters.get("ivf")
    if not isinstance(ivf, Mapping) or "disable_bucket_scan" not in ivf:
        return
    if ivf["disable_bucket_scan"] is not False:
        raise ValueError(
            "IVF routing-only mode (disable_bucket_scan) is not supported by VSAGVectorStore"
        )
