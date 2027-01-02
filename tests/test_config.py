import unittest
from unittest.mock import AsyncMock

from axon import Axon, resolve_config
from axon.core.coordinator import Coordinator
from axon.core.errors import ConfigurationError
from axon.settings.runtime import CheckpointConfig, RuntimeConfig


class ConfigTests(unittest.TestCase):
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

    # Report the offending path before unpacking settings into a dataclass.
    def test_invalid_sections(self) -> None:
        cases = [
            ({"generation": {"typo": True}}, "generation.typo"),
            ({"models": {"example": None}}, "models.example"),
            ({"models": {"example": {"typo": True}}}, "models.example.typo"),
            ({"models": {"chat": {"api": {"provider": "demo", "typo": True}}}}, "models.chat.api.typo"),
            ({"checkpoints": {"model": {"retreis": 1}}}, "checkpoints.model.retreis"),
        ]
        for settings, path in cases:
            with self.subTest(path=path):
                with self.assertRaises(ConfigurationError) as error:
                    Axon(config=settings)
                self.assertIn(path, str(error.exception))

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

                with self.assertRaises(ConnectionError):
                    await coordinator.run("model", unavailable)
                self.assertEqual(unavailable.await_count, retries + 1)
