import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from axon import Axon, AxonConnectionError, AxonError, resolve_config
from axon.core.coordinator import Coordinator
from axon.core.errors import ConfigurationError
from axon.settings.instance import InstanceConfig
from axon.settings.models import GenerationConfig
from axon.settings.runtime import CheckpointConfig, RuntimeConfig


class ConfigTests(unittest.TestCase):
    # Direct settings must resolve the same four path properties as dictionary settings.
    def test_direct_instance_paths(self) -> None:
        instance = InstanceConfig(directory="demo")
        self.assertEqual(instance.directory, Path("demo"))
        for key, folder in (("model_path", "weights"), ("memory_path", "memory"), ("log_path", "logs"), ("voice_path", "voice")):
            with self.subTest(key=key):
                self.assertEqual(getattr(instance, key), Path("demo") / folder)
                override = InstanceConfig(directory=Path("demo"), **{f"_{key}": "custom"})
                self.assertEqual(getattr(override, key), Path("custom"))
                with self.assertRaisesRegex(ConfigurationError, key):
                    InstanceConfig(directory=Path("demo"), **{f"_{key}": False})

        for value in (None, False, 1, "  ", []):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigurationError, "instance.directory"):
                InstanceConfig(directory=value)

    # Catch invalid sampling parameters before constructing a model manager.
    def test_invalid_sampling(self) -> None:
        for key in ("temperature", "top_p", "top_k", "repetition_penalty"):
            for value in ("1", True, False, None, [], -1, float("nan"), float("inf"), float("-inf")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ConfigurationError, key):
                    Axon(config={"generation": {key: value}})

        for key, value in (("temperature", 0), ("temperature", 10**400), ("top_p", 1.01), ("top_k", 1.5), ("repetition_penalty", 0)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ConfigurationError, key):
                GenerationConfig(**{key: value})

    # Preserve disabled sampling options and normalize numeric values for the local provider.
    def test_sampling_boundaries(self) -> None:
        config = resolve_config({"generation": {"temperature": 2, "top_p": 1, "top_k": 0, "repetition_penalty": 2}})
        for value in (config.generation.temperature, config.generation.top_p, config.generation.repetition_penalty):
            self.assertIsInstance(value, float)
        self.assertEqual(config.generation.top_k, 0)
        self.assertEqual(GenerationConfig(do_sample=False, temperature=0).temperature, 0.0)
        self.assertEqual(GenerationConfig(top_p=0).top_p, 0.0)

    # Zero disables retries, but a worker pool always needs at least one slot.
    def test_integer_limits(self) -> None:
        self.assertEqual(RuntimeConfig(max_workers=1).max_workers, 1)
        self.assertEqual(CheckpointConfig(retries=0).retries, 0)
        with self.assertRaises(ConfigurationError):
            RuntimeConfig(max_workers=0)

        for value in (-1, True, False, 1.5, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(ConfigurationError):
                    RuntimeConfig(max_workers=value)
                with self.assertRaises(ConfigurationError):
                    CheckpointConfig(retries=value)

    # Both built-in and custom checkpoint policies must validate retry counts.
    def test_negative_retries(self) -> None:
        for name in ("model", "custom"):
            with self.subTest(name=name), self.assertRaisesRegex(ConfigurationError, "retries"):
                Axon(config={"checkpoints": {name: {"retries": -1}}})

    # Reject invalid timeouts before a request or stream can start.
    def test_invalid_timeouts(self) -> None:
        for value in ("60", True, False, None, 0, -1, float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(request=value), self.assertRaisesRegex(ConfigurationError, "request_timeout"):
                Axon(config={"runtime": {"request_timeout": value}})
            with self.subTest(checkpoint=value), self.assertRaisesRegex(ConfigurationError, "timeout"):
                Axon(config={"checkpoints": {"model": {"timeout": value}}})

            for stream in ("text_stream", "audio_stream"):
                for key in ("first_chunk_timeout", "idle_timeout", "checkpoint_wait_timeout"):
                    with self.subTest(stream=stream, key=key, value=value), self.assertRaisesRegex(ConfigurationError, key):
                        Axon(config={"runtime": {stream: {key: value}}})

    # A zero delay allows an immediate retry, but invalid durations must fail early.
    def test_retry_delay(self) -> None:
        for value in ("1", True, False, None, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigurationError, "retry_delay"):
                Axon(config={"checkpoints": {"generation": {"retry_delay": value}}})

        self.assertEqual(CheckpointConfig(retry_delay=0).retry_delay, 0)
        self.assertEqual(CheckpointConfig(retry_delay=0.25).retry_delay, 0.25)
        self.assertEqual(RuntimeConfig(request_timeout=0.5).request_timeout, 0.5)

    # Token limits must be positive whole numbers for both the prompt and the reply.
    def test_token_limits(self) -> None:
        for value in ("100", True, False, None, 0, -1, 1.0, 1.5):
            with self.subTest(reply=value), self.assertRaisesRegex(ConfigurationError, "max_new_tokens"):
                Axon(config={"generation": {"max_new_tokens": value}})
            with self.subTest(context=value), self.assertRaisesRegex(ConfigurationError, "context_length"):
                Axon(config={"models": {"chat": {"context_length": value}}})

        config = resolve_config({"generation": {"max_new_tokens": 1}, "models": {"chat": {"context_length": 2}}})
        self.assertEqual(config.generation.max_new_tokens, 1)
        self.assertEqual(config.models["chat"].context_length, 2)

    # Report the offending path before unpacking settings into a dataclass.
    def test_invalid_sections(self) -> None:
        cases = [
            ({"generation": {"typo": True}}, "generation.typo"),
            ({"models": {"example": None}}, "models.example"),
            ({"models": {"example": {"typo": True}}}, "models.example.typo"),
            ({"models": {"chat": {"api": {"provider": "demo", "typo": True}}}}, "models.chat.api.typo"),
            ({"checkpoints": {"model": {"retreis": 1}}}, "checkpoints.model.retreis"),
            ({"runtime": {"typo": True}}, "runtime.typo"),
            ({"runtime": {"text_stream": {"typo": 1}}}, "runtime.text_stream.typo"),
            ({"runtime": {"audio_stream": {"typo": 1}}}, "runtime.audio_stream.typo"),
            ({"runtime": {"text_stream": []}}, "runtime.text_stream"),
            ({"runtime": {"audio_stream": None}}, "runtime.audio_stream"),
            ({"logging": {"typo": True}}, "logging.typo"),
            ({"instance": {"typo": True}}, "instance.typo"),
        ]
        for settings, path in cases:
            with self.subTest(path=path):
                with self.assertRaises(ConfigurationError) as error:
                    Axon(config=settings)
                self.assertIn(path, str(error.exception))

    # Applications can catch every invalid storage path through the public SDK error.
    def test_invalid_instance_paths(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "base_dir"):
            resolve_config(base_dir=False)

        for key in ("directory", "model_path", "memory_path", "log_path", "voice_path"):
            for value in (None, False, 42, [], "  "):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(AxonError) as error:
                        Axon(config={"instance": {key: value}})
                    self.assertIsInstance(error.exception, ConfigurationError)
                    self.assertIn(f"instance.{key}", str(error.exception))

    # Valid paths and partial overrides keep their usual resolution rules.
    def test_storage_and_stream_overrides(self) -> None:
        root = Path.cwd()
        config = resolve_config({
            "instance": {"directory": Path("demo"), "model_path": "models", "log_path": root / "logs"},
            "runtime": {"text_stream": {"idle_timeout": 8}, "audio_stream": {"first_chunk_timeout": 12}},
            "logging": {"console": False},
        }, base_dir=root)
        self.assertEqual(config.instance.model_path, root / "demo" / "models")
        self.assertEqual(config.instance.log_path, root / "logs")
        self.assertEqual(config.runtime.text_stream.idle_timeout, 8)
        self.assertEqual(config.runtime.audio_stream.first_chunk_timeout, 12)
        self.assertEqual(config.runtime.audio_stream.idle_timeout, 5.0)
        self.assertFalse(config.logging.console)

    # Preserve explicit overrides and the other defaults on a built-in policy.
    def test_partial_settings(self) -> None:
        config = resolve_config({
            "models": {"chat": {"source": "conversation", "api": None}},
            "generation": {"do_sample": False},
            "checkpoints": {"model": {"retries": 2, "retry_delay": 0}},
        })
        self.assertEqual(config.models["chat"].backend, "pytorch")
        self.assertFalse(config.generation.do_sample)
        self.assertEqual(config.checkpoints["model"].retries, 2)
        self.assertEqual(config.checkpoints["model"].retry_delay, 0)
        self.assertEqual(config.checkpoints["model"].timeout, 45.0)


class CheckpointRetryTests(unittest.IsolatedAsyncioTestCase):
    # Retries count additional attempts after the first connection failure.
    async def test_attempt_count(self) -> None:
        for retries in (0, 1, 2):
            with self.subTest(retries=retries):
                config = resolve_config({"checkpoints": {"model": {"retries": retries, "retry_delay": 0}}})
                coordinator = Coordinator(config.checkpoints)
                unavailable = AsyncMock(side_effect=ConnectionError("Model unavailable."))

                with self.assertRaises(AxonConnectionError) as error:
                    await coordinator.run("model", unavailable)
                self.assertIsInstance(error.exception.__cause__, ConnectionError)
                self.assertEqual(unavailable.await_count, retries + 1)
