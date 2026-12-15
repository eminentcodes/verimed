from __future__ import annotations

import socket
from dataclasses import dataclass
from urllib.parse import urlparse

from selfgraph import HydraDBStore, KuzuStore, SelfGraph

from .config import Settings, hydra_token, settings
from .schema import SCHEMA


@dataclass
class GraphHandle:
    graph: SelfGraph
    backend: str
    fallback_reason: str | None = None

    @property
    def is_hydra(self) -> bool:
        return self.backend == "HydraDBStore"


def _port_open(uri: str, timeout: float = 1.5) -> bool:
    parsed = urlparse(uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 7687
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _make_hydra(cfg: Settings) -> HydraDBStore:
    token = hydra_token()
    if not token:
        raise RuntimeError(
            "HydraDB token missing; run `make up` or set HYDRA_TOKEN_FILE / HYDRA_TOKEN"
        )
    return HydraDBStore(cfg.hydra_uri, auth=(cfg.hydra_user, token))


async def open_graph(cfg: Settings | None = None) -> GraphHandle:
    cfg = cfg or settings()
    mode = cfg.store.lower()
    fallback_reason: str | None = None
    store = None

    if mode in {"hydra", "hydradb", "bolt"}:
        store = _make_hydra(cfg)
    elif mode in {"local", "kuzu", "sqlite"}:
        cfg.kuzu_path.parent.mkdir(parents=True, exist_ok=True)
        store = KuzuStore(str(cfg.kuzu_path))
    else:
        if hydra_token() and _port_open(cfg.hydra_uri):
            try:
                store = _make_hydra(cfg)
            except Exception as exc:
                fallback_reason = f"HydraDB unavailable ({exc})"
        else:
            fallback_reason = "HydraDB not reachable; using embedded KuzuStore"

    if store is None:
        if not cfg.allow_local_fallback:
            raise RuntimeError(fallback_reason or "no graph store configured")
        cfg.kuzu_path.parent.mkdir(parents=True, exist_ok=True)
        store = KuzuStore(str(cfg.kuzu_path))

    graph = SelfGraph(
        store=store,
        schema=SCHEMA,
        contradiction="supersede",
        level="light",
    )
    try:
        await graph.initialize()
    except Exception as exc:
        if not cfg.allow_local_fallback or mode in {"hydra", "hydradb", "bolt"}:
            raise
        fallback_reason = f"{type(store).__name__} initialize failed ({exc}); using KuzuStore"
        try:
            await graph.close()
        except Exception:
            pass
        cfg.kuzu_path.parent.mkdir(parents=True, exist_ok=True)
        store = KuzuStore(str(cfg.kuzu_path))
        graph = SelfGraph(
            store=store,
            schema=SCHEMA,
            contradiction="supersede",
            level="light",
        )
        await graph.initialize()

    return GraphHandle(graph=graph, backend=type(store).__name__, fallback_reason=fallback_reason)


async def graph_counts(handle: GraphHandle) -> dict[str, int | None]:
    store = getattr(handle.graph, "store", None)
    if store is None:
        store = getattr(handle.graph, "_store", None)
    if store is None:
        return out
    out: dict[str, int | None] = {"nodes": None, "edges": None}
    for key, method in (("nodes", "count_nodes_by_ns"), ("edges", "count_edges_by_ns")):
        fn = getattr(store, method, None)
        if fn is None:
            continue
        try:
            result = fn("default")
            if hasattr(result, "__await__"):
                result = await result
            out[key] = int(result)
        except Exception:
            pass
    return out

