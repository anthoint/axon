import asyncio
import gc
import subprocess
import sys
import unittest
from importlib.util import find_spec
from inspect import CORO_CLOSED, getcoroutinestate
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from axon import Axon, AxonConnectionError, AxonError, AxonTimeoutError, Config, Conversation, resolve_config
from axon.core.checkpoints import Checkpoints
from axon.core.coordinator import Coordinator
from axon.core.errors import ConfigurationError
from axon.settings.runtime import CheckpointConfig, StreamTimeoutConfig
from axon.streaming import stream_text


class SetupErrorTests(unittest.TestCase):
    # A prebuilt configuration must contain resolved model settings.
    def test_invalid_config_snapshot(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "models.chat"):
            Config(instance=resolve_config().instance, models={"chat": {}})

    # Start without site packages to exercise a missing local backend dependency.
    def test_missing_dependencies(self) -> None:
        main = Path(__file__).resolve().parents[1] / "main.py"
        result = subprocess.run([sys.executable, "-B", "-E", "-S", str(main)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn("PyTorch", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


class ClientErrorTests(unittest.IsolatedAsyncioTestCase):
    # Use an in-memory provider so failures need no model files or network calls.
    def setUp(self) -> None:
        self.provider = SimpleNamespace(generate=AsyncMock(return_value="ok"))
        self.backend = SimpleNamespace(load=AsyncMock(return_value=self.provider), unload=AsyncMock())
        self.client = self.make_client()

    # Give each client its own model cache and checkpoint policies.
    def make_client(self, **settings) -> Axon:
        client = Axon(config={"models": {"chat": {"backend": "test"}}, **settings})
        client.register_backend("test", self.backend)
        self.addAsyncCleanup(client.shutdown)
        return client

    # Startup and shutdown errors must both keep the backend's original cause.
    async def test_load_and_unload(self) -> None:
        failure = OSError("backend failure")
        self.backend.load.side_effect = failure
        with self.assertRaises(AxonError) as caught:
            await self.client.create()
        self.assertIs(caught.exception.__cause__, failure)

        self.backend.load.side_effect = None
        await self.client.create()
        self.backend.unload.side_effect = failure
        with self.assertRaises(AxonError) as caught:
            await self.client.shutdown()
        self.backend.unload.side_effect = None
        self.assertIs(caught.exception.__cause__, failure)

    # A translated connection failure must still trigger a model load retry.
    async def test_retry_loading(self) -> None:
        self.backend.load.side_effect = [ConnectionError(), self.provider]
        client = self.make_client(checkpoints={"model": {"retries": 1, "retry_delay": 0}})
        self.assertEqual(await client.execute("hello"), "ok")
        self.assertEqual(self.backend.load.await_count, 2)

    # Cancelling one waiter must leave the other caller's load and failure intact.
    async def test_shared_load(self) -> None:
        started, release = asyncio.Event(), asyncio.Event()

        async def load(settings):
            started.set()
            await release.wait()
            raise OSError("load failed")

        self.backend.load.side_effect = load
        first = asyncio.create_task(self.client.execute("one"))
        second = asyncio.create_task(self.client.execute("two"))
        await asyncio.wait_for(started.wait(), timeout=2)
        first.cancel()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await first
        with self.assertRaises(AxonError) as caught:
            await second
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(self.backend.load.await_count, 1)

    # Preserve existing SDK errors, and chain errors from an external provider once.
    async def test_generation(self) -> None:
        original = ConfigurationError("invalid configuration")
        self.provider.generate.side_effect = original
        with self.assertRaises(ConfigurationError) as caught:
            await self.client.execute("hello")
        self.assertIs(caught.exception, original)

        failure = ConnectionError("offline")
        self.provider.generate.side_effect = failure
        with self.assertRaises(AxonConnectionError) as caught:
            await self.client.execute("hello")
        self.assertIs(caught.exception.__cause__, failure)

    # A tool failure must be an Axon error even inside the provider's invoke callback.
    async def test_tool(self) -> None:
        def broken_tool():
            raise KeyError("missing input")

        async def generate(messages, settings, *, tools, invoke):
            return await invoke("lookup", {})

        self.client.register_capability("lookup", broken_tool)
        self.client.give("lookup")
        self.provider.generate_with_tools = generate
        with self.assertRaisesRegex(AxonError, "lookup") as caught:
            await self.client.execute("hello")
        self.assertIsInstance(caught.exception.__cause__, KeyError)

    # A timed-out synchronous tool can return a coroutine after its caller has left.
    async def test_late_tool_coroutine(self) -> None:
        release = Event()
        returned = []
        calls = []

        async def result():
            calls.append("ran")
            return "ok"

        def tool():
            release.wait(2)
            returned.append(result())
            return returned[-1]

        async def generate(messages, settings, *, tools, invoke):
            return await invoke("lookup", {})

        self.provider.generate_with_tools = generate
        client = self.make_client(runtime={"request_timeout": 0.1})
        client.register_capability("lookup", tool)
        client.give("lookup")
        try:
            with self.assertRaises(AxonTimeoutError):
                await client.execute("hello")
        finally:
            release.set()
            await client.shutdown()

        self.assertEqual(len(returned), 1)
        self.addCleanup(returned[0].close)
        self.assertEqual(getcoroutinestate(returned[0]), CORO_CLOSED)
        self.assertEqual(calls, [])

        # A tool that finishes on time must still run its returned coroutine exactly once.
        self.client.register_capability("lookup", tool)
        self.client.give("lookup")
        self.assertEqual(await self.client.execute("hello"), "ok")
        self.assertEqual(calls, ["ran"])

    # A late future can already have failed or can fail after Axon has shut down.
    async def test_late_tool_futures(self) -> None:
        loop = asyncio.get_running_loop()
        warnings = []
        self.addCleanup(loop.set_exception_handler, loop.get_exception_handler())
        loop.set_exception_handler(lambda _, context: warnings.append(context["message"]))

        async def generate(messages, settings, *, tools, invoke):
            return await invoke("lookup", {})

        self.provider.generate_with_tools = generate
        for kind in ("failed", "pending", "task", "cancelled"):
            warnings.clear()
            release = Event()
            finish = asyncio.Event()

            async def background():
                await finish.wait()
                raise OSError("late task failure")

            future = asyncio.create_task(background()) if kind == "task" else loop.create_future()
            if kind == "failed":
                future.set_exception(OSError("early failure"))
            elif kind == "cancelled":
                future.cancel()

            def tool():
                release.wait(2)
                return future

            client = self.make_client(runtime={"request_timeout": 0.05})
            client.register_capability("lookup", tool)
            client.give("lookup")
            with self.subTest(kind=kind):
                try:
                    with self.assertRaises(AxonTimeoutError):
                        await client.execute("hello")
                finally:
                    release.set()
                    await asyncio.wait_for(client.shutdown(), timeout=1)

                if kind == "pending":
                    future.set_exception(OSError("late future failure"))
                if kind == "task":
                    self.assertFalse(future.done())
                    finish.set()

                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertTrue(future.done())
                del future
                await asyncio.sleep(0)
                gc.collect(0)
                self.assertEqual(warnings, [])

    # Visible text must never trigger a replay or a partial history commit.
    async def test_failure_after_first_chunk(self) -> None:
        async def stream(messages, settings):
            yield "partial"
            raise ValueError("late failure")

        self.provider.stream = stream
        for callback, expected in ((None, ValueError), (AsyncMock(side_effect=RuntimeError()), RuntimeError)):
            session = Conversation()
            chunks = self.client.stream("hello", session=session, on_chunk=callback)
            self.assertEqual(await anext(chunks), "partial")
            with self.assertRaises(AxonError) as caught:
                await anext(chunks)
            self.assertIsInstance(caught.exception.__cause__, expected)
            self.assertEqual(session.get_messages(), [])

    # Retry a translated connection error only before the first visible chunk.
    async def test_stream_retries(self) -> None:
        attempts = 0

        async def stream(messages, settings):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ConnectionError("retry")
            yield "first"
            raise TimeoutError("stop")

        self.provider.stream = stream
        client = self.make_client(checkpoints={"generation": {"retries": 3, "retry_delay": 0}})
        chunks = client.stream("hello")
        self.assertEqual(await anext(chunks), "first")
        with self.assertRaises(AxonTimeoutError):
            await anext(chunks)
        self.assertEqual(attempts, 2)

    # A failing provider cleanup must preserve each deadline and the original retry policy.
    async def test_deadlines_during_stream_cleanup(self) -> None:
        async def stall(*args):
            await asyncio.Event().wait()

        for field in ("first_chunk_timeout", "idle_timeout", "checkpoint_wait_timeout"):
            attempts = 0
            session = Conversation()
            output = []

            async def stream(messages, settings):
                nonlocal attempts
                attempts += 1
                try:
                    if field != "first_chunk_timeout":
                        yield "visible"
                    await stall()
                finally:
                    raise OSError("cleanup failed")

            self.provider.stream = stream
            client = self.make_client(
                runtime={"text_stream": {field: 0.02}},
                checkpoints={"generation": {"retries": 1, "retry_delay": 0}},
            )
            callback = stall if field == "checkpoint_wait_timeout" else None
            with self.subTest(field=field):
                with self.assertRaises(AxonTimeoutError) as caught:
                    async for part in client.stream("hello", session=session, on_chunk=callback):
                        output.append(part)
                self.assertEqual(attempts, 2 if field == "first_chunk_timeout" else 1)
                self.assertEqual(output, [] if field == "first_chunk_timeout" else ["visible"])
                self.assertEqual(session.get_messages(), [])
                if field == "checkpoint_wait_timeout":
                    self.assertIsInstance(caught.exception.__cause__, TimeoutError)
                    self.assertIsInstance(caught.exception.__context__, OSError)
                else:
                    self.assertIsInstance(caught.exception.__cause__, OSError)

    # A callback can also report a timeout before Axon's own timer expires.
    async def test_callback_failure_during_stream_cleanup(self) -> None:
        async def stream(messages, settings):
            try:
                yield "first"
            finally:
                raise OSError("cleanup failed")

        self.provider.stream = stream
        for failure, expected in ((TimeoutError(), AxonTimeoutError), (ConnectionError(), AxonConnectionError), (ValueError(), AxonError)):
            chunks = self.client.stream("hello", on_chunk=AsyncMock(side_effect=failure))
            self.assertEqual(await anext(chunks), "first")
            with self.subTest(failure=failure), self.assertRaises(expected) as caught:
                await anext(chunks)
            self.assertIs(caught.exception.__cause__, failure)
            self.assertIsInstance(caught.exception.__context__, OSError)

    # An early exit must also translate errors raised by the source's cleanup.
    async def test_stream_close(self) -> None:
        async def source():
            try:
                yield "partial"
            finally:
                raise RuntimeError("cleanup failed")

        stream = stream_text(source(), StreamTimeoutConfig())
        self.assertEqual(await anext(stream), "partial")
        with self.assertRaises(AxonError) as caught:
            await stream.aclose()
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)

    # A provider's failing cleanup must not turn a cancelled request into a normal failure.
    async def test_cancellation_during_stream_cleanup(self) -> None:
        for stage in ("first", "idle", "callback"):
            started = asyncio.Event()
            session = Conversation()

            async def stall(*args):
                started.set()
                await asyncio.Event().wait()

            async def stream(messages, settings):
                try:
                    if stage != "first":
                        yield "partial"
                    await stall()
                finally:
                    raise OSError("cleanup failed")

            async def consume():
                callback = stall if stage == "callback" else None
                async for _ in self.client.stream("hello", session=session, on_chunk=callback):
                    pass

            self.provider.stream = stream
            task = asyncio.create_task(consume())
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel("stop")
            with self.subTest(stage=stage):
                with self.assertRaises(asyncio.CancelledError) as caught:
                    await task
                self.assertTrue(task.cancelled())
                self.assertEqual(caught.exception.args, ("stop",))
                self.assertIsInstance(caught.exception.__cause__, AxonError)
                self.assertIsInstance(caught.exception.__cause__.__cause__, OSError)
                self.assertEqual(session.get_messages(), [])

    # A cancellation caught before this stream started must not mask a provider failure.
    async def test_earlier_cancellation(self) -> None:
        async def source():
            yield "first"
            raise ValueError("provider failed")

        task = asyncio.current_task()
        task.cancel()
        try:
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.sleep(0)
            chunks = stream_text(source(), StreamTimeoutConfig())
            self.assertEqual(await anext(chunks), "first")
            with self.assertRaises(AxonError) as caught:
                await anext(chunks)
            self.assertIsInstance(caught.exception.__cause__, ValueError)
        finally:
            task.uncancel()

    # Each timer should produce the same catchable SDK timeout with its own cause.
    async def test_deadlines(self) -> None:
        async def stall(*args):
            await asyncio.Event().wait()

        self.provider.generate.side_effect = stall
        client = self.make_client(runtime={"request_timeout": 0.03})
        with self.assertRaises(AxonTimeoutError) as caught:
            await client.execute("hello")
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)

        for field in ("first_chunk_timeout", "idle_timeout", "checkpoint_wait_timeout"):
            async def stream(messages, settings):
                if field != "first_chunk_timeout":
                    yield "first"
                await stall()

            self.provider.stream = stream
            client = self.make_client(runtime={"text_stream": {field: 0.02}})
            callback = stall if field == "checkpoint_wait_timeout" else None
            with self.subTest(field=field), self.assertRaises(AxonTimeoutError) as caught:
                async for _ in client.stream("hello", on_chunk=callback):
                    pass
            self.assertIsInstance(caught.exception.__cause__, TimeoutError)

    # The caller's cancellation must still reach the provider and release the turn.
    async def test_cancellation(self) -> None:
        started = asyncio.Event()

        async def slow(messages, settings):
            started.set()
            await asyncio.Event().wait()

        self.provider.generate.side_effect = slow
        task = asyncio.create_task(self.client.execute("hello"))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.client.shutdown()

    # A worker may finish after its caller and must still be drained without loop warnings.
    async def test_late_worker_failure(self) -> None:
        loop = asyncio.get_running_loop()
        warnings = []
        self.addCleanup(loop.set_exception_handler, loop.get_exception_handler())
        loop.set_exception_handler(lambda _, context: warnings.append(context["message"]))
        started = asyncio.Event()
        release = Event()

        def count_tokens(messages):
            loop.call_soon_threadsafe(started.set)
            release.wait(2)
            raise ValueError("late failure")

        self.provider.count_tokens = count_tokens
        client = self.make_client(runtime={"request_timeout": 0.1})
        try:
            with self.assertRaises(AxonTimeoutError):
                await client.execute("hello")
            self.assertTrue(started.is_set())
        finally:
            release.set()
            await client.shutdown()
        await asyncio.sleep(0)
        gc.collect(0)
        self.assertEqual(warnings, [])


class CheckpointErrorTests(unittest.IsolatedAsyncioTestCase):
    # Timing out one waiter must leave the checkpoint usable by the others.
    async def test_waiters(self) -> None:
        checkpoints = Checkpoints({"result"})
        with self.assertRaises(AxonTimeoutError):
            await checkpoints.wait_for("result", timeout=0.01)

        failure = ValueError("failed")
        checkpoints.fail("result", failure)
        for _ in range(2):
            with self.assertRaises(AxonError) as caught:
                await checkpoints.wait_for("result")
            self.assertIs(caught.exception.__cause__, failure)

    # A standalone checkpoint can fail without anyone awaiting its result.
    async def test_unobserved_checkpoint(self) -> None:
        loop = asyncio.get_running_loop()
        warnings = []
        self.addCleanup(loop.set_exception_handler, loop.get_exception_handler())
        loop.set_exception_handler(lambda _, context: warnings.append(context["message"]))
        coordinator = Coordinator({"work": CheckpointConfig()})
        await coordinator.execute("work", AsyncMock(side_effect=ValueError("failed")))
        del coordinator
        gc.collect(0)
        await asyncio.sleep(0)
        self.assertEqual(warnings, [])


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Local backend dependencies unavailable.")
class LocalErrorTests(unittest.IsolatedAsyncioTestCase):
    # Verify the real local backend rejects bad settings before reading any weights.
    async def test_local_settings(self) -> None:
        from axon.models.local import PyTorchBackend

        cases = [
            {"source": ""}, {"source": None}, {"source": "nonexistent-axon-test-directory"},
            {"device": "invalid"}, {"device": "cuda"}, {"dtype": "invalid"}, {"dtype": []},
        ]
        with patch("axon.models.local.device.torch.cuda.is_available", return_value=False):
            for settings in cases:
                with self.subTest(settings=settings), self.assertRaises(AxonError):
                    client = Axon(config={"models": {"chat": {"source": ".", "device": "cpu", **settings}}})
                    client.register_backend("pytorch", PyTorchBackend(Path.cwd()))
                    try:
                        await client.create()
                    finally:
                        await client.shutdown()
