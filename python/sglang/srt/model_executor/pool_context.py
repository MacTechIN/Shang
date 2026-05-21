# python/sglang/srt/model_executor/pool_context.py
"""Process-lifetime KV pool globals — one slot for the target runner, one for draft.

Target runner calls set_kv_pools(); draft runner calls set_draft_kv_pools().
The two slots are independent, so neither runner can clobber the other's pool
reference regardless of initialization order or async-scheduler interleaving.

Model-layer code that executes under the target forward uses get_token_to_kv_pool()
/ get_req_to_token_pool(). Code that executes under the draft forward (or that
temporarily needs the draft's pool, e.g. frozen-KV MTP context managers) uses
get_draft_token_to_kv_pool() / get_draft_req_to_token_pool().

Both sets are set once in ModelRunner.__init__ after init_memory_pool() and are
treated as process-lifetime constants thereafter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool

# Target (main) runner pools
_req_to_token_pool: Optional["ReqToTokenPool"] = None
_token_to_kv_pool: Optional["KVCache"] = None

# Draft runner pools
_draft_req_to_token_pool: Optional["ReqToTokenPool"] = None
_draft_token_to_kv_pool: Optional["KVCache"] = None


def set_kv_pools(
    req_to_token_pool: "ReqToTokenPool",
    token_to_kv_pool: "KVCache",
) -> None:
    """Set target-runner pool refs. Call once in ModelRunner.__init__."""
    global _req_to_token_pool, _token_to_kv_pool
    _req_to_token_pool = req_to_token_pool
    _token_to_kv_pool = token_to_kv_pool


def get_token_to_kv_pool() -> "KVCache":
    assert (
        _token_to_kv_pool is not None
    ), "token_to_kv_pool not initialized — call set_kv_pools() after init_memory_pool()."
    return _token_to_kv_pool


def get_req_to_token_pool() -> "ReqToTokenPool":
    assert (
        _req_to_token_pool is not None
    ), "req_to_token_pool not initialized — call set_kv_pools() after init_memory_pool()."
    return _req_to_token_pool


def set_draft_kv_pools(
    req_to_token_pool: "ReqToTokenPool",
    token_to_kv_pool: "KVCache",
) -> None:
    """Set draft-runner pool refs. Call once in draft ModelRunner.__init__."""
    global _draft_req_to_token_pool, _draft_token_to_kv_pool
    _draft_req_to_token_pool = req_to_token_pool
    _draft_token_to_kv_pool = token_to_kv_pool


def get_draft_token_to_kv_pool() -> "KVCache":
    assert (
        _draft_token_to_kv_pool is not None
    ), "draft token_to_kv_pool not initialized — call set_draft_kv_pools() after init_memory_pool()."
    return _draft_token_to_kv_pool


def get_draft_req_to_token_pool() -> "ReqToTokenPool":
    assert (
        _draft_req_to_token_pool is not None
    ), "draft req_to_token_pool not initialized — call set_draft_kv_pools() after init_memory_pool()."
    return _draft_req_to_token_pool
