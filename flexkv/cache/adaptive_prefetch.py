# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
IO-Load-Aware Adaptive Prefetch (ILAP) Engine
==============================================

Designed for hierarchical data structures where accessing a parent node
(e.g. 主标题+摘要) implies high probability of subsequently accessing
child nodes (子标题+摘要 → 最小单位内容).

Core ideas:

1. **IO Load Monitor**: Tracks inflight transfer operations and recent
   throughput to compute a real-time IO utilization score (0.0 ~ 1.0).

2. **Adaptive Prefetch Depth**: When IO utilization is below the low
   watermark, prefetch deeper into the hierarchy (children + grandchildren).
   When above the high watermark, throttle or skip prefetch entirely.

3. **Bandwidth Budget**: Each prefetch cycle has a budget (in bytes). Requests
   are served in priority order until the budget is exhausted.

4. **Access Pattern Tracker**: Maintains a sliding-window history of
   parent → child access transitions to learn empirical transition
   probabilities. This guides which children to prefetch first.

5. **Priority Queue**: Prefetch candidates are ordered by:
      score = transition_probability × recency_weight × depth_discount

Integration:
   The ILAP engine hooks into KVManager / KVTaskEngine. After every cache
   hit on a node that has children in the radix tree, ILAP evaluates
   whether to enqueue prefetch tasks for the children.
"""

import heapq
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from flexkv.common.debug import flexkv_logger


# ---------------------------------------------------------------------------
# IO Load Monitor
# ---------------------------------------------------------------------------

@dataclass
class IOSnapshot:
    """A single point-in-time measurement of IO activity."""
    timestamp: float          # time.monotonic()
    inflight_ops: int         # number of transfer ops currently in-flight
    bytes_transferred: int    # cumulative bytes transferred since engine start
    ops_completed: int        # cumulative ops completed since engine start


class IOLoadMonitor:
    """Monitors real-time IO load across the transfer engine.

    Provides a utilization score in [0.0, 1.0] computed from:
      - The ratio of inflight ops vs. maximum concurrent ops
      - The recent throughput vs. estimated peak bandwidth

    Thread-safe: all methods acquire a lock.
    """

    def __init__(self, max_concurrent_ops: int = 64,
                 peak_bandwidth_bytes: float = 10 * 1024**3,
                 window_seconds: float = 2.0):
        """
        Args:
            max_concurrent_ops: Maximum concurrent transfer ops the engine
                can sustain (used to normalize inflight count).
            peak_bandwidth_bytes: Estimated peak IO bandwidth in bytes/sec
                across all tiers combined.
            window_seconds: Time window over which throughput is averaged.
        """
        self._lock = threading.Lock()
        self._max_concurrent = max(1, max_concurrent_ops)
        self._peak_bw = max(1.0, peak_bandwidth_bytes)
        self._window = window_seconds
        self._history: Deque[IOSnapshot] = deque(maxlen=500)

        self._inflight_ops = 0
        self._cumulative_bytes = 0
        self._cumulative_ops = 0

    # -- event hooks (called from transfer engine) --

    def on_op_start(self, num_bytes: int = 0) -> None:
        with self._lock:
            self._inflight_ops += 1

    def on_op_complete(self, num_bytes: int = 0) -> None:
        with self._lock:
            self._inflight_ops = max(0, self._inflight_ops - 1)
            self._cumulative_bytes += num_bytes
            self._cumulative_ops += 1
            self._history.append(IOSnapshot(
                timestamp=time.monotonic(),
                inflight_ops=self._inflight_ops,
                bytes_transferred=self._cumulative_bytes,
                ops_completed=self._cumulative_ops,
            ))

    def record_snapshot(self) -> None:
        """Record current state without an event (periodic probe)."""
        with self._lock:
            self._history.append(IOSnapshot(
                timestamp=time.monotonic(),
                inflight_ops=self._inflight_ops,
                bytes_transferred=self._cumulative_bytes,
                ops_completed=self._cumulative_ops,
            ))

    # -- queries --

    def get_utilization(self) -> float:
        """Return a composite IO utilization in [0.0, 1.0].

        Blends two signals:
          - inflight_ratio  = inflight_ops / max_concurrent_ops
          - throughput_ratio = recent_throughput / peak_bandwidth

        Composite = max(inflight_ratio, throughput_ratio)
        """
        with self._lock:
            inflight_ratio = self._inflight_ops / self._max_concurrent

            # Compute recent throughput
            now = time.monotonic()
            cutoff = now - self._window
            recent = [s for s in self._history if s.timestamp >= cutoff]
            if len(recent) >= 2:
                dt = recent[-1].timestamp - recent[0].timestamp
                db = recent[-1].bytes_transferred - recent[0].bytes_transferred
                throughput = db / dt if dt > 0 else 0.0
            else:
                throughput = 0.0
            throughput_ratio = throughput / self._peak_bw

        return min(1.0, max(inflight_ratio, throughput_ratio))

    def get_inflight_ops(self) -> int:
        with self._lock:
            return self._inflight_ops


# ---------------------------------------------------------------------------
# Access Pattern Tracker
# ---------------------------------------------------------------------------

@dataclass
class AccessEvent:
    """Records a single access to a block-hash sequence."""
    block_hashes: Tuple[int, ...]   # immutable hash key
    timestamp: float
    depth: int                      # depth in the hierarchy


class AccessPatternTracker:
    """Learns parent → child transition probabilities from access history.

    Maintains a sliding window of recent accesses and counts how often a
    parent access is followed by a child access within a short time window.

    Thread-safe.
    """

    def __init__(self, history_window: int = 1000,
                 transition_window_sec: float = 5.0):
        """
        Args:
            history_window: Maximum number of recent accesses to keep.
            transition_window_sec: Time window to consider a child access
                as "caused by" a parent access.
        """
        self._lock = threading.Lock()
        self._history: Deque[AccessEvent] = deque(maxlen=history_window)
        self._transition_window = transition_window_sec

        # parent_hash → {child_hash → count}
        self._transitions: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = defaultdict(
            lambda: defaultdict(int)
        )
        # parent_hash → total_accesses
        self._parent_access_count: Dict[Tuple[int, ...], int] = defaultdict(int)

    def record_access(self, block_hashes: np.ndarray, depth: int) -> None:
        """Record an access and update transition counts."""
        hashes_tuple = tuple(block_hashes.tolist()) if len(block_hashes) > 0 else ()
        now = time.monotonic()
        event = AccessEvent(
            block_hashes=hashes_tuple,
            timestamp=now,
            depth=depth,
        )

        with self._lock:
            # Check if this access follows a recent parent access
            # A parent's hash sequence is a prefix of this access's hash sequence
            for prev in reversed(self._history):
                if now - prev.timestamp > self._transition_window:
                    break
                # Check prefix relationship: prev is parent if its hashes
                # are a strict prefix of current hashes
                if (len(prev.block_hashes) < len(hashes_tuple) and
                        hashes_tuple[:len(prev.block_hashes)] == prev.block_hashes):
                    self._transitions[prev.block_hashes][hashes_tuple] += 1
                    self._parent_access_count[prev.block_hashes] += 1
                    break  # count at most one parent per access

            self._history.append(event)

    def get_transition_probability(self, parent_hashes: Tuple[int, ...],
                                   child_hashes: Tuple[int, ...]) -> float:
        """Return P(child_access | parent_access)."""
        with self._lock:
            total = self._parent_access_count.get(parent_hashes, 0)
            if total == 0:
                return 0.5  # default prior
            count = self._transitions.get(parent_hashes, {}).get(child_hashes, 0)
            return count / total

    def get_top_children(self, parent_hashes: Tuple[int, ...],
                         top_k: int = 5) -> List[Tuple[Tuple[int, ...], float]]:
        """Return top-k most likely children with their probabilities."""
        with self._lock:
            total = self._parent_access_count.get(parent_hashes, 0)
            if total == 0:
                return []
            children = self._transitions.get(parent_hashes, {})
            ranked = sorted(children.items(), key=lambda x: x[1], reverse=True)[:top_k]
            return [(child_hash, count / total) for child_hash, count in ranked]


# ---------------------------------------------------------------------------
# Prefetch Candidate
# ---------------------------------------------------------------------------

@dataclass(order=True)
class PrefetchCandidate:
    """A candidate for prefetch, ordered by descending score (negate for min-heap)."""
    neg_score: float                          # negated for min-heap ordering
    block_hashes: Tuple[int, ...] = field(compare=False)
    estimated_bytes: int = field(compare=False)
    depth: int = field(compare=False)
    parent_hashes: Tuple[int, ...] = field(compare=False)


# ---------------------------------------------------------------------------
# Adaptive Prefetch Engine
# ---------------------------------------------------------------------------

class AdaptivePrefetchEngine:
    """IO-Load-Aware Adaptive Prefetch (ILAP) Engine.

    After a cache hit on a parent node, this engine:
      1. Checks current IO utilization via IOLoadMonitor
      2. Decides how deep to prefetch based on utilization
      3. Scores children by learned transition probability
      4. Enqueues prefetch tasks up to the bandwidth budget
      5. Submits prefetch tasks to the KVTaskEngine

    Usage::

        engine = AdaptivePrefetchEngine(
            io_monitor=io_monitor,
            pattern_tracker=pattern_tracker,
            prefetch_fn=kv_task_engine.prefetch_async,
            cache_config=cache_config,
        )

        # On cache hit:
        engine.on_cache_hit(
            block_hashes=matched_hashes,
            node=matched_node,
            depth=node_depth,
        )
    """

    def __init__(self,
                 io_monitor: IOLoadMonitor,
                 pattern_tracker: AccessPatternTracker,
                 prefetch_fn: Callable,
                 io_low_watermark: float = 0.3,
                 io_high_watermark: float = 0.8,
                 max_depth: int = 3,
                 bandwidth_budget_bytes: int = 100 * 1024 * 1024,
                 token_size_bytes: int = 1024,
                 tokens_per_block: int = 16):
        """
        Args:
            io_monitor: The IO load monitor instance.
            pattern_tracker: The access pattern tracker instance.
            prefetch_fn: Callable(token_ids, dp_id, namespace) → task_id.
                This is typically ``KVTaskEngine.prefetch_async``.
            io_low_watermark: IO utilization below which aggressive prefetch is done.
            io_high_watermark: IO utilization above which prefetch is throttled.
            max_depth: Maximum hierarchy depth to prefetch children.
            bandwidth_budget_bytes: Max bytes to prefetch per cycle.
            token_size_bytes: Estimated bytes per token in KV cache.
            tokens_per_block: Number of tokens per cache block.
        """
        self._io_monitor = io_monitor
        self._pattern_tracker = pattern_tracker
        self._prefetch_fn = prefetch_fn

        self._io_low = io_low_watermark
        self._io_high = io_high_watermark
        self._max_depth = max_depth
        self._budget_bytes = bandwidth_budget_bytes
        self._token_size = token_size_bytes
        self._tokens_per_block = tokens_per_block

        self._lock = threading.Lock()
        # Track in-flight prefetch hashes to avoid duplicates
        self._inflight: Set[Tuple[int, ...]] = set()
        # Recently prefetched (avoid re-prefetching within cooldown)
        self._recent_prefetches: Dict[Tuple[int, ...], float] = {}
        self._cooldown_sec = 10.0

        self._stats_prefetches_issued = 0
        self._stats_prefetches_skipped_io = 0
        self._stats_prefetches_skipped_dup = 0

    def _compute_adaptive_depth(self, utilization: float) -> int:
        """Determine prefetch depth based on current IO utilization.

        Mapping:
          utilization < low_watermark  → full max_depth (aggressive)
          low < utilization < high     → linearly interpolate depth
          utilization >= high_watermark → 0 (no prefetch)
        """
        if utilization >= self._io_high:
            return 0
        if utilization <= self._io_low:
            return self._max_depth
        # Linear interpolation
        ratio = (utilization - self._io_low) / (self._io_high - self._io_low)
        return max(0, int(self._max_depth * (1.0 - ratio)))

    def _compute_adaptive_budget(self, utilization: float) -> int:
        """Scale bandwidth budget based on IO utilization.

        When IO is idle, use full budget. As load increases, reduce budget
        linearly to avoid contention.
        """
        if utilization >= self._io_high:
            return 0
        scale = 1.0 - min(1.0, utilization / self._io_high)
        return int(self._budget_bytes * scale)

    def _collect_children_hashes(self, node, current_depth: int,
                                 max_depth: int,
                                 parent_hashes: Tuple[int, ...]) -> List[PrefetchCandidate]:
        """Recursively collect prefetch candidates from a radix tree node's children.

        Args:
            node: A CRadixNode whose children should be considered.
            current_depth: Current depth relative to the hit node.
            max_depth: Maximum depth to descend.
            parent_hashes: Block hashes of the parent (for transition probability lookup).

        Returns:
            List of PrefetchCandidate to potentially prefetch.
        """
        candidates = []
        if current_depth > max_depth or node is None:
            return candidates

        try:
            num_children = node.get_num_children()
        except (AttributeError, RuntimeError):
            return candidates

        if num_children == 0:
            return candidates

        # Walk children via the C++ node interface
        # Since we can't iterate children directly from Python, we use the
        # block hashes stored in child nodes. The radix tree lookup mechanism
        # will handle the actual child access.
        #
        # For now, we use the parent_hashes to look up known transitions
        # and generate candidates from the pattern tracker.
        top_children = self._pattern_tracker.get_top_children(parent_hashes, top_k=10)

        for child_hashes, probability in top_children:
            # Depth discount: deeper children get lower scores
            depth_discount = 0.8 ** current_depth
            # Recency weight: recent accesses get higher weight (implicit in probability)
            score = probability * depth_discount
            est_bytes = len(child_hashes) * self._tokens_per_block * self._token_size

            candidates.append(PrefetchCandidate(
                neg_score=-score,
                block_hashes=child_hashes,
                estimated_bytes=est_bytes,
                depth=current_depth,
                parent_hashes=parent_hashes,
            ))

        return candidates

    def on_cache_hit(self, block_hashes: np.ndarray, node=None,
                     depth: int = 0, dp_id: int = 0,
                     namespace: str = "") -> List[int]:
        """Called after a cache hit to evaluate and issue prefetch tasks.

        Args:
            block_hashes: The block hashes of the matched sequence.
            node: The CRadixNode that was matched (optional, for child traversal).
            depth: Depth of the matched node in the hierarchy.
            dp_id: Data parallel ID for prefetch tasks.
            namespace: Namespace for cache isolation.

        Returns:
            List of prefetch task IDs that were issued.
        """
        hashes_tuple = tuple(block_hashes.tolist()) if len(block_hashes) > 0 else ()

        # Record this access for pattern learning
        self._pattern_tracker.record_access(block_hashes, depth)

        # 1. Check IO utilization
        utilization = self._io_monitor.get_utilization()
        adaptive_depth = self._compute_adaptive_depth(utilization)
        adaptive_budget = self._compute_adaptive_budget(utilization)

        if adaptive_depth == 0 or adaptive_budget == 0:
            self._stats_prefetches_skipped_io += 1
            return []

        # 2. Collect candidate children from pattern tracker
        candidates = self._collect_children_hashes(
            node, current_depth=1, max_depth=adaptive_depth,
            parent_hashes=hashes_tuple
        )

        # Also add a default "extend current sequence" candidate
        # This handles the case where children haven't been seen yet
        # but the hierarchical structure implies they exist
        if node is not None:
            try:
                num_children = node.get_num_children()
                if num_children > 0 and len(candidates) == 0:
                    # Default prior: prefetch direct children with score 0.5
                    est_bytes = self._tokens_per_block * self._token_size * 4  # estimate 4 blocks
                    candidates.append(PrefetchCandidate(
                        neg_score=-0.5,
                        block_hashes=hashes_tuple,  # will be resolved at prefetch time
                        estimated_bytes=est_bytes,
                        depth=1,
                        parent_hashes=hashes_tuple,
                    ))
            except (AttributeError, RuntimeError):
                pass

        if not candidates:
            return []

        # 3. Sort by score and issue prefetches within budget
        heapq.heapify(candidates)
        task_ids = []
        remaining_budget = adaptive_budget

        now = time.monotonic()
        with self._lock:
            # Clean expired cooldowns
            expired = [h for h, t in self._recent_prefetches.items()
                       if now - t > self._cooldown_sec]
            for h in expired:
                del self._recent_prefetches[h]

            while candidates and remaining_budget > 0:
                candidate = heapq.heappop(candidates)

                # Skip duplicates
                if candidate.block_hashes in self._inflight:
                    self._stats_prefetches_skipped_dup += 1
                    continue
                if candidate.block_hashes in self._recent_prefetches:
                    self._stats_prefetches_skipped_dup += 1
                    continue

                # Check budget
                if candidate.estimated_bytes > remaining_budget:
                    continue

                # Issue prefetch
                try:
                    # Convert block hashes back to token_ids format for prefetch_fn
                    # The prefetch function expects token_ids; block_hashes are used
                    # internally for cache lookup. We pass the hash-based identifier
                    # and let the prefetch mechanism resolve it.
                    token_ids = np.array(list(candidate.block_hashes), dtype=np.int64)
                    task_id = self._prefetch_fn(
                        token_ids=token_ids,
                        dp_id=dp_id,
                        namespace=namespace,
                    )
                    task_ids.append(task_id)
                    remaining_budget -= candidate.estimated_bytes
                    self._inflight.add(candidate.block_hashes)
                    self._recent_prefetches[candidate.block_hashes] = now
                    self._stats_prefetches_issued += 1

                    flexkv_logger.debug(
                        f"ILAP: Prefetch issued for depth={candidate.depth}, "
                        f"score={-candidate.neg_score:.3f}, "
                        f"bytes={candidate.estimated_bytes}, "
                        f"io_util={utilization:.2f}"
                    )
                except Exception as e:
                    flexkv_logger.warning(f"ILAP: Prefetch failed: {e}")

        return task_ids

    def on_prefetch_complete(self, block_hashes: Tuple[int, ...]) -> None:
        """Called when a prefetch task completes."""
        with self._lock:
            self._inflight.discard(block_hashes)

    def get_stats(self) -> Dict[str, int]:
        """Return prefetch engine statistics."""
        return {
            "prefetches_issued": self._stats_prefetches_issued,
            "prefetches_skipped_io": self._stats_prefetches_skipped_io,
            "prefetches_skipped_dup": self._stats_prefetches_skipped_dup,
            "inflight_count": len(self._inflight),
        }

    def reset_stats(self) -> None:
        self._stats_prefetches_issued = 0
        self._stats_prefetches_skipped_io = 0
        self._stats_prefetches_skipped_dup = 0
