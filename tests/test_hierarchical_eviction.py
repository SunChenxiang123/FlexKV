"""
Tests for the Hierarchical Heat Propagation (HHP) eviction algorithm
and the IO-Load-Aware Adaptive Prefetch (ILAP) engine.
"""

import time
import threading
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from flexkv.cache.adaptive_prefetch import (
    IOLoadMonitor,
    IOSnapshot,
    AccessPatternTracker,
    AdaptivePrefetchEngine,
    PrefetchCandidate,
)

# =========================================================================
# IOLoadMonitor Tests
# =========================================================================

class TestIOLoadMonitor:
    def test_initial_utilization_is_zero(self):
        monitor = IOLoadMonitor(max_concurrent_ops=64)
        assert monitor.get_utilization() == 0.0
        assert monitor.get_inflight_ops() == 0

    def test_inflight_ops_tracking(self):
        monitor = IOLoadMonitor(max_concurrent_ops=10)
        monitor.on_op_start()
        monitor.on_op_start()
        assert monitor.get_inflight_ops() == 2

        monitor.on_op_complete(num_bytes=1024)
        assert monitor.get_inflight_ops() == 1

        monitor.on_op_complete(num_bytes=2048)
        assert monitor.get_inflight_ops() == 0

    def test_inflight_does_not_go_negative(self):
        monitor = IOLoadMonitor(max_concurrent_ops=10)
        monitor.on_op_complete(num_bytes=100)
        assert monitor.get_inflight_ops() == 0

    def test_utilization_from_inflight(self):
        monitor = IOLoadMonitor(max_concurrent_ops=10)
        for _ in range(5):
            monitor.on_op_start()
        util = monitor.get_utilization()
        # 5/10 = 0.5
        assert util >= 0.5

    def test_utilization_caps_at_one(self):
        monitor = IOLoadMonitor(max_concurrent_ops=2)
        for _ in range(10):
            monitor.on_op_start()
        assert monitor.get_utilization() <= 1.0

    def test_record_snapshot(self):
        monitor = IOLoadMonitor()
        monitor.record_snapshot()
        # Should not raise

    def test_thread_safety(self):
        monitor = IOLoadMonitor(max_concurrent_ops=100)
        errors = []

        def writer():
            try:
                for _ in range(100):
                    monitor.on_op_start()
                    monitor.on_op_complete(num_bytes=512)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert monitor.get_inflight_ops() == 0


# =========================================================================
# AccessPatternTracker Tests
# =========================================================================

class TestAccessPatternTracker:
    def test_record_and_retrieve(self):
        tracker = AccessPatternTracker(history_window=100, transition_window_sec=5.0)
        parent_hashes = np.array([100, 200], dtype=np.int64)
        child_hashes = np.array([100, 200, 300], dtype=np.int64)

        tracker.record_access(parent_hashes, depth=0)
        tracker.record_access(child_hashes, depth=1)

        prob = tracker.get_transition_probability(
            tuple(parent_hashes.tolist()),
            tuple(child_hashes.tolist()),
        )
        assert prob > 0.0

    def test_default_prior_for_unknown(self):
        tracker = AccessPatternTracker()
        prob = tracker.get_transition_probability((1, 2, 3), (1, 2, 3, 4))
        # Default prior for unknown parent
        assert prob == 0.5

    def test_multiple_children(self):
        tracker = AccessPatternTracker(history_window=100, transition_window_sec=10.0)
        parent = np.array([10], dtype=np.int64)
        child_a = np.array([10, 20], dtype=np.int64)
        child_b = np.array([10, 30], dtype=np.int64)

        # Access parent → child_a three times, parent → child_b once
        for _ in range(3):
            tracker.record_access(parent, depth=0)
            tracker.record_access(child_a, depth=1)
        tracker.record_access(parent, depth=0)
        tracker.record_access(child_b, depth=1)

        top = tracker.get_top_children(tuple(parent.tolist()), top_k=5)
        assert len(top) == 2
        # child_a should have higher probability
        child_a_tuple = tuple(child_a.tolist())
        child_b_tuple = tuple(child_b.tolist())
        probs = {h: p for h, p in top}
        assert probs[child_a_tuple] > probs[child_b_tuple]

    def test_empty_hashes(self):
        tracker = AccessPatternTracker()
        tracker.record_access(np.array([], dtype=np.int64), depth=0)
        # Should not raise

    def test_get_top_children_empty(self):
        tracker = AccessPatternTracker()
        top = tracker.get_top_children((999, 888), top_k=5)
        assert top == []


# =========================================================================
# AdaptivePrefetchEngine Tests
# =========================================================================

class TestAdaptivePrefetchEngine:
    def _make_engine(self, io_util=0.0, mock_prefetch=None):
        """Helper to create an engine with controllable IO utilization."""
        monitor = IOLoadMonitor(max_concurrent_ops=10)
        tracker = AccessPatternTracker(history_window=100)
        if mock_prefetch is None:
            mock_prefetch = MagicMock(return_value=42)

        engine = AdaptivePrefetchEngine(
            io_monitor=monitor,
            pattern_tracker=tracker,
            prefetch_fn=mock_prefetch,
            io_low_watermark=0.3,
            io_high_watermark=0.8,
            max_depth=3,
            bandwidth_budget_bytes=10 * 1024 * 1024,
            token_size_bytes=128,
            tokens_per_block=16,
        )
        # Inject IO utilization
        monitor.get_utilization = MagicMock(return_value=io_util)
        return engine, monitor, tracker, mock_prefetch

    def test_compute_adaptive_depth_low_io(self):
        engine, *_ = self._make_engine(io_util=0.1)
        assert engine._compute_adaptive_depth(0.1) == 3  # max depth

    def test_compute_adaptive_depth_high_io(self):
        engine, *_ = self._make_engine(io_util=0.9)
        assert engine._compute_adaptive_depth(0.9) == 0  # no prefetch

    def test_compute_adaptive_depth_mid_io(self):
        engine, *_ = self._make_engine(io_util=0.55)
        depth = engine._compute_adaptive_depth(0.55)
        assert 0 < depth < 3

    def test_compute_adaptive_budget_zero_at_high(self):
        engine, *_ = self._make_engine()
        assert engine._compute_adaptive_budget(0.9) == 0

    def test_compute_adaptive_budget_full_at_zero(self):
        engine, *_ = self._make_engine()
        budget = engine._compute_adaptive_budget(0.0)
        assert budget == 10 * 1024 * 1024

    def test_no_prefetch_when_io_high(self):
        engine, _, _, mock_fn = self._make_engine(io_util=0.9)
        block_hashes = np.array([1, 2, 3], dtype=np.int64)
        task_ids = engine.on_cache_hit(block_hashes=block_hashes)
        assert task_ids == []
        mock_fn.assert_not_called()

    def test_prefetch_issued_when_io_low(self):
        """When IO is low and there are known children, prefetch should trigger."""
        engine, monitor, tracker, mock_fn = self._make_engine(io_util=0.1)

        parent = np.array([10, 20], dtype=np.int64)
        child = np.array([10, 20, 30], dtype=np.int64)

        # Train the tracker
        tracker.record_access(parent, depth=0)
        tracker.record_access(child, depth=1)

        # Simulate a cache hit on parent with a node that has children
        mock_node = MagicMock()
        mock_node.get_num_children.return_value = 2
        mock_node.get_depth.return_value = 0

        task_ids = engine.on_cache_hit(
            block_hashes=parent,
            node=mock_node,
            depth=0,
        )
        # Should have issued at least one prefetch
        assert len(task_ids) > 0
        mock_fn.assert_called()

    def test_no_duplicate_prefetch(self):
        engine, _, tracker, mock_fn = self._make_engine(io_util=0.1)

        parent = np.array([10, 20], dtype=np.int64)
        child = np.array([10, 20, 30], dtype=np.int64)

        tracker.record_access(parent, depth=0)
        tracker.record_access(child, depth=1)

        mock_node = MagicMock()
        mock_node.get_num_children.return_value = 2
        mock_node.get_depth.return_value = 0

        # First hit
        engine.on_cache_hit(block_hashes=parent, node=mock_node, depth=0)
        call_count_1 = mock_fn.call_count

        # Second hit (should be deduplicated)
        engine.on_cache_hit(block_hashes=parent, node=mock_node, depth=0)
        call_count_2 = mock_fn.call_count

        # Should not issue more prefetches for the same children
        assert call_count_2 == call_count_1

    def test_on_prefetch_complete(self):
        engine, *_ = self._make_engine()
        hashes = (1, 2, 3)
        engine._inflight.add(hashes)
        engine.on_prefetch_complete(hashes)
        assert hashes not in engine._inflight

    def test_get_stats(self):
        engine, *_ = self._make_engine()
        stats = engine.get_stats()
        assert "prefetches_issued" in stats
        assert "prefetches_skipped_io" in stats
        assert "prefetches_skipped_dup" in stats
        assert "inflight_count" in stats

    def test_reset_stats(self):
        engine, *_ = self._make_engine()
        engine._stats_prefetches_issued = 10
        engine.reset_stats()
        assert engine._stats_prefetches_issued == 0


# =========================================================================
# PrefetchCandidate Tests
# =========================================================================

class TestPrefetchCandidate:
    def test_ordering(self):
        """Candidates should be ordered by neg_score (min-heap: lowest neg_score first = highest actual score)."""
        c1 = PrefetchCandidate(neg_score=-0.9, block_hashes=(1,), estimated_bytes=100, depth=1, parent_hashes=(0,))
        c2 = PrefetchCandidate(neg_score=-0.3, block_hashes=(2,), estimated_bytes=200, depth=2, parent_hashes=(0,))

        # c1 has higher actual score (0.9), so neg_score is more negative
        assert c1 < c2  # In min-heap, c1 comes first


# =========================================================================
# Integration-style test: HHP eviction via CacheEngineAccel
# =========================================================================

class TestHierarchicalEvictionConfig:
    """Tests that the 'hierarchical' eviction policy is accepted by CacheEngineAccel."""

    def test_hierarchical_policy_accepted(self):
        """CacheEngineAccel should accept 'hierarchical' as a valid policy."""
        from flexkv.cache.cache_engine import _VALID_EVICTION_POLICIES
        assert 'hierarchical' in _VALID_EVICTION_POLICIES
