import asyncio
import time
import unittest

from prometheus_client import CollectorRegistry

from promethion.instrumentation import Metrics


class MetricsInstrumentationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # create a fresh registry and a Metrics instance per test
        self.registry = CollectorRegistry()
        # small buckets for faster histogram behavior in tests
        self.metrics = Metrics(
            namespace="unittest",
            registry=self.registry,
            buckets=(0.01, 0.1),
        )

    async def test_sync_decorator_preserves_return_and_types_and_records_metrics(self):
        @self.metrics.instrument("sync_test", labels={"a": "1"})
        def add(x: int, y: int) -> dict:
            return {"sum": x + y}

        out = add(2, 3)
        self.assertIsInstance(out, dict)
        self.assertEqual(out["sum"], 5)

        cnt = self.registry.get_sample_value(
            "unittest_sync_test_total", labels={"a": "1"}
        )
        self.assertEqual(cnt, 1.0)

        hcount = self.registry.get_sample_value(
            "unittest_sync_test_seconds_count", labels={"a": "1"}
        )
        self.assertEqual(hcount, 1.0)

        g = self.registry.get_sample_value(
            "unittest_sync_test_in_progress", labels={"a": "1"}
        )
        self.assertIn(g, (0.0, None))

    async def test_async_decorator_preserves_return_and_metrics(self):
        @self.metrics.instrument("async_test", labels={"b": "x"})
        async def double(n: int) -> int:
            await asyncio.sleep(0.005)
            return n * 2

        r = await double(6)
        self.assertEqual(r, 12)

        cnt = self.registry.get_sample_value(
            "unittest_async_test_total", labels={"b": "x"}
        )
        self.assertEqual(cnt, 1.0)
        hcount = self.registry.get_sample_value(
            "unittest_async_test_seconds_count", labels={"b": "x"}
        )
        self.assertEqual(hcount, 1.0)

    async def test_context_manager_increments_inprogress_and_records_latency(self):
        labels = {"c": "z"}
        with self.metrics.instrument("ctx_test", labels=labels):
            g_inside = self.registry.get_sample_value(
                "unittest_ctx_test_in_progress", labels=labels
            )
            self.assertEqual(g_inside, 1.0)
            time.sleep(0.005)

        g_after = self.registry.get_sample_value(
            "unittest_ctx_test_in_progress", labels=labels
        )
        self.assertIn(g_after, (0.0, None))

        hcount = self.registry.get_sample_value(
            "unittest_ctx_test_seconds_count", labels=labels
        )
        self.assertEqual(hcount, 1.0)

    async def test_concurrent_async_decorated_calls_no_state_sharing(self):
        @self.metrics.instrument("concurrent_test", labels={"k": "v"})
        async def work(i, delay):
            await asyncio.sleep(delay)
            return i

        tasks = [
            asyncio.create_task(work(i, 0.005 + (i % 3) * 0.002)) for i in range(20)
        ]
        results = await asyncio.gather(*tasks)
        self.assertEqual(results, list(range(20)))

        cnt = self.registry.get_sample_value(
            "unittest_concurrent_test_total", labels={"k": "v"}
        )
        self.assertEqual(cnt, 20.0)
        hcount = self.registry.get_sample_value(
            "unittest_concurrent_test_seconds_count", labels={"k": "v"}
        )
        self.assertEqual(hcount, 20.0)

    async def test_exception_propagation_and_exception_counter(self):
        @self.metrics.instrument("exc_test", labels={"e": "1"})
        def raising():
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            raising()

        exc_count = self.registry.get_sample_value(
            "unittest_exc_test_exceptions_total", labels={"e": "1"}
        )
        self.assertEqual(exc_count, 1.0)

        g = self.registry.get_sample_value(
            "unittest_exc_test_in_progress", labels={"e": "1"}
        )
        self.assertIn(g, (0.0, None))

    async def test_decorator_on_bound_method_preserves_self_and_return(self):
        """Decorating an instance method keeps method binding and metrics work."""

        class C:
            def __init__(self, base):
                self.base = base

            def add(self, x):
                return self.base + x

        # We cannot use self.metrics in decorator at
        # class-creation time in this test scope,
        # so apply decorator dynamically to simulate typical usage:
        c = C(10)
        # apply decorator manually using the Metrics instance:
        decorated = self.metrics.instrument("method_test", labels={"m": "1"})(C.add)
        # bind to instance
        bound = decorated.__get__(c, C)
        res = bound(5)
        self.assertEqual(res, 15)

        cnt = self.registry.get_sample_value(
            "unittest_method_test_total", labels={"m": "1"}
        )
        self.assertEqual(cnt, 1.0)

    async def test_nested_contexts_and_decorator_interaction(self):
        @self.metrics.instrument("nested_deco", labels={"n": "a"})
        def simple(x):
            return x * 2

        # call decorated function inside a context with different key/labels
        with self.metrics.instrument("outer_ctx", labels={"o": "1"}):
            r = simple(3)
            self.assertEqual(r, 6)

        # both metrics should be recorded once
        self.assertEqual(
            self.registry.get_sample_value(
                "unittest_nested_deco_total", labels={"n": "a"}
            ),
            1.0,
        )
        self.assertEqual(
            self.registry.get_sample_value(
                "unittest_outer_ctx_total", labels={"o": "1"}
            ),
            1.0,
        )

    async def test_decorator_without_parentheses_uses_function_name(self):
        # Using the Metrics instance directly as a decorator (no parentheses)
        @self.metrics.instrument
        def plain(x):
            return x + 1

        out = plain(2)
        self.assertEqual(out, 3)

        # function name 'plain' should be used as key (with namespace prefix)
        # metric name: unittest_plain_total
        cnt = self.registry.get_sample_value("unittest_plain_total")
        self.assertEqual(cnt, 1.0)

    async def test_label_mismatch_raises_value_error(self):
        @self.metrics.instrument(key="plain", labels={"some": "label"})
        def plain():
            # only for testing instrumentation
            pass

        plain()

        with self.assertRaises(ValueError):

            @self.metrics.instrument(key="plain", labels={"different": "label"})
            def plain2():
                # only for testing instrumentation
                pass

            plain2()

    async def test_inc_count_behaviour(self):
        self.metrics.inc_count("inc_plain")
        v1 = self.registry.get_sample_value("unittest_inc_plain_total")
        self.assertEqual(v1, 1.0)

        self.metrics.inc_count("inc_labeled", labels={"z": "t"}, amount=2.5)
        v2 = self.registry.get_sample_value(
            "unittest_inc_labeled_total", labels={"z": "t"}
        )
        self.assertEqual(v2, 2.5)

        self.metrics.inc_count("inc_labeled", labels={"z": "t"}, amount=1.5)
        v3 = self.registry.get_sample_value(
            "unittest_inc_labeled_total", labels={"z": "t"}
        )
        assert isinstance(v3, float)
        self.assertAlmostEqual(v3, 4.0)

        self.metrics.inc_count("inc_plain", amount=3.0)
        v4 = self.registry.get_sample_value("unittest_inc_plain_total")
        assert isinstance(v4, float)
        self.assertAlmostEqual(v4, 4.0)


if __name__ == "__main__":
    unittest.main()
