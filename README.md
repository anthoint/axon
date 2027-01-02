# Axon

**A Python SDK for running local language models and coordinating their work.**

Load a model once, share it across independent conversations, and choose between a complete reply and a stream of text. Axon manages model loading, context limits, retries, cancellation, and shutdown.

## Why Axon?

In biology, an **axon** is the part of a neuron that carries electrical signals away from the cell body toward other cells.

**You, the developer, are the neuron. Axon is the connector.** You decide what your application does, which models it uses, and which tools each model can call. Axon carries requests and results between those components.

[Quick start](#quick-start) · [Python SDK](#python-sdk) · [Configuration](#configuration) · [Tools and custom backends](#tools-and-custom-backends) · [Request lifecycle](#request-lifecycle) · [Troubleshooting](#troubleshooting)

> **Axon 0.2.0 · V2 architecture** — The public interface is still evolving. The built-in backend runs local text models with PyTorch and Transformers. Hosted API adapters, persistent memory, and speech generation are planned.

## Quick start

Use Python 3.12 or newer and a compatible local chat model. Axon selects CUDA when PyTorch reports it available and otherwise uses the CPU. If you want to try Axon without model weights, install the SDK and jump to the [glossary example](#tools-and-custom-backends).

### 1. Install the SDK

```sh
git clone https://github.com/anthoint/axon.git
cd axon
python -m venv .venv
```

Run the remaining commands from the repository root. Activate the environment in **Windows PowerShell**.

```powershell
.\.venv\Scripts\Activate.ps1
```

On **macOS or Linux**, use the following command.

```sh
source .venv/bin/activate
```

Install the package and its dependencies in editable mode. The distribution name is `anthoint-axon` and the Python import is `axon`.

```sh
python -m pip install -e .
```

### 2. Put a chat model on disk

The terminal looks in `instances/default/weights/conversation/`. If you already have a compatible model there, skip the download.

The following example downloads [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) using the Hugging Face CLI.

```sh
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir instances/default/weights/conversation
```

Keep the weights, model configuration, tokenizer, and chat template together. The local backend reads these files from disk and can run offline after setup. Git ignores `instances/`.

### 3. Start a conversation

```sh
python main.py
```

At the `You:` prompt, enter a message. Try a follow-up to see how the session carries context between turns. Use `/clear` to reset the conversation. Both `/exit` and `/quit` shut down the client.

| Command | Effect |
| --- | --- |
| `python main.py --help` | Show available options without loading weights. |
| `python main.py --no-stream` | Wait for the complete reply before printing it. |
| `python main.py --max-new-tokens 128` | Limit each reply to 128 new tokens. |
| `python main.py --model other-chat` | Load `instances/default/weights/other-chat/`. An absolute directory path also works. |

## Python SDK

[`main.py`](main.py) is a terminal application built with the public SDK. The following example uses the same backend in a script. Save it as `example.py` in the repository root and run `python example.py`.

```python
import asyncio
from contextlib import aclosing

from axon import Axon, Conversation
from axon.models.local import PyTorchBackend


async def main() -> None:
    ai = Axon(config={
        "models": {"chat": {"source": "conversation"}},
        "generation": {"max_new_tokens": 96},
    })
    ai.register_backend("pytorch", PyTorchBackend(ai.config.instance.model_path))
    session = Conversation()  # Reuse this object for follow-up questions.

    try:
        await ai.create()
        context = ai.inject(instructions="Answer in one sentence.")
        reply = await ai.execute("What is a coroutine?", context=context, session=session)
        print(reply)

        # Close the stream even if the consumer stops reading early.
        async with aclosing(ai.stream("Give me a Python example.", session=session)) as chunks:
            async for chunk in chunks:
                print(chunk, end="", flush=True)
        print()
    finally:
        await ai.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
```

### Create, Inject, Execute, Give

The four operations form Axon's CIEG interface. For a basic chat, register a backend, call `create()`, and use `execute()` or `stream()`. Add instructions and tool grants when the application needs them.

| Operation | What it does |
| --- | --- |
| `await ai.create()` | Load enabled models marked for startup. A model with `load_on_startup=False` loads on first use. |
| `ai.inject(instructions=...)` | Build a temporary request context. Pass it as `context=` on the turns where it should apply. |
| `await ai.execute(text, ...)` | Return one complete reply. Use `ai.stream(text, ...)` as an async iterator for incremental output. |
| `ai.give(name, model=...)` | Allow one model to use a previously registered capability. The provider must support tool calls. |

### Conversation lifetime

- Omit `session=` for an independent request. Reuse a `Conversation` for follow-ups, or create separate sessions for different users.
- Axon serializes turns within one session. It saves the user message and reply together after a successful turn. Cancelling or closing a stream early leaves partial text out of history.
- `session.get_messages()` returns a copy. `session.clear()` resets history and prevents an older in-flight turn from writing its reply back into the cleared session.
- `ai.inject()` leaves saved history unchanged. For an instruction that should persist in a session, use `session.add_message("system", "...")` before the first turn.

## Configuration

Pass a partial settings dictionary or a resolved `Config` to `Axon(config=...)`. Omitted settings keep their defaults. Define at least one enabled model for chat and register its backend on the client.

Three names serve different purposes in the example above.

| Name | Meaning |
| --- | --- |
| `chat` | Application alias. Pass `model="chat"` to select it when multiple models are enabled. |
| `conversation` | Model source. The local backend resolves relative names under `ai.config.instance.model_path`. |
| `pytorch` | Backend registration name. Axon selects this by default for local models. |

Use `resolve_config()` when your application needs an explicit storage root. By default the SDK uses the current working directory. The terminal uses the directory containing `main.py`.

```python
from pathlib import Path

from axon import ConfigSettings, resolve_config


settings: ConfigSettings = {
    "models": {"chat": {"source": "conversation", "context_length": 8192}},
    "generation": {"temperature": 0.4, "max_new_tokens": 256},
    "runtime": {"text_stream": {"idle_timeout": 10.0}},
    "checkpoints": {"model": {"retries": 1, "retry_delay": 0.5}},
}

config = resolve_config(settings, base_dir=Path.cwd())
print(config.instance.model_path)
```

Use `ai = Axon(config=config)` in the SDK example to apply these settings. The single `idle_timeout` override keeps both other streaming deadlines intact.

Axon validates sampling settings before model loading. Use finite numbers for `temperature`, `top_p`, and `repetition_penalty`. Temperature must be positive unless `do_sample=False`, which also allows zero. Set `top_p` between 0 and 1 inclusive, `top_k` to a non-negative integer, and `repetition_penalty` to a positive number.

See the [configuration resolver](axon/config.py) and the settings for [instance paths](axon/settings/instance.py), [models and sampling](axon/settings/models.py), and [runtime policies](axon/settings/runtime.py).

## Tools and custom backends

An application registers a Python function with `register_capability()`. Registration alone gives no model permission to use it. A separate `give()` call grants access by model alias.

During `execute()`, a provider that implements `generate_with_tools()` receives the granted names and a request-scoped `invoke` callback. The callback checks the model's permissions before running the handler.

**Tool support** — The built-in PyTorch backend generates and streams text but does not call tools. Tool callbacks are available through `execute()` with a custom provider that implements `generate_with_tools()`.

<details>
<summary>Run a tool example without downloading model weights</summary>

This example uses a small Python backend that looks up a definition. The same request produces a different result after the application grants permission. No language model or external service is involved.

```python
import asyncio

from axon import Axon


def define(term: str) -> str:
    glossary = {"SDK": "Software development kit"}
    return glossary.get(term.upper(), "Unknown term")


class GlossaryBackend:
    async def load(self, settings):
        return self  # This example uses the backend itself as the loaded resource.

    async def unload(self, model):
        pass

    async def generate(self, messages, settings):
        return "No glossary access"

    async def generate_with_tools(self, messages, settings, *, tools, invoke):
        if "define" in tools:
            return await invoke("define", {"term": messages[-1]["content"]})
        return await self.generate(messages, settings)


async def main() -> None:
    ai = Axon(config={"models": {"reader": {"backend": "glossary"}}})
    ai.register_backend("glossary", GlossaryBackend())
    ai.register_capability("define", define)

    try:
        await ai.create()
        print(await ai.execute("SDK"))  # Prints 'No glossary access'.
        ai.give("define", model="reader")
        print(await ai.execute("SDK"))  # Prints 'Software development kit'.
    finally:
        await ai.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
```

</details>

For an integration, implement `load(settings)` and `unload(model)` as async methods. The loaded resource provides async `generate()` for complete replies and an async generator `stream()` for streaming. A synchronous `count_tokens(messages)` method lets Axon trim prompts to the model's context budget. See the [backend protocols](axon/models/base.py) and [local implementation](axon/models/local/backend.py).

## Request lifecycle

```mermaid
flowchart TD
    A["execute or stream"] --> B["Select a model and open a turn"]
    B --> C["Model checkpoint · reuse or load the model"]
    C --> D["Context checkpoint · prepare the prompt"]
    D --> E{"Generation"}
    E -->|execute| F["Validate the complete reply"]
    E -->|stream| G["Yield chunks until the stream finishes"]
    F --> H["Commit the turn if a session was supplied"]
    G --> H
```

Each request gets its own [coordinator](axon/core/coordinator.py) and [checkpoints](axon/core/checkpoints.py). The [model manager](axon/models/manager.py) shares an in-flight load between callers requesting the same model. By default it can load up to four different models concurrently.

For the local backend, Axon reserves `max_new_tokens` for the reply and fits the newest complete turns into the remaining context window. It preserves leading system instructions and the latest user message. Trimming affects only the prompt sent to the model. If the required text alone exceeds the budget, Axon raises a validation error.

### Deadlines and retries

| Scope | Default | What the timer covers |
| --- | --- | --- |
| `model` checkpoint | 45 s | One attempt to obtain a model for a turn. |
| `context` checkpoint | 5 s | One attempt to check and trim the prompt. |
| `generation` checkpoint | 60 s | One non-streaming generation attempt. |
| `runtime.request_timeout` | 60 s | Loading, context preparation, and generation together in `execute()`. |
| `first_chunk_timeout` | 60 s | Waiting for the first nonempty text chunk. |
| `idle_timeout` | 5 s | Waiting for the next nonempty chunk. |
| `checkpoint_wait_timeout` | 60 s | Running the optional async `on_chunk` callback after a chunk is consumed. |

The last three settings live under `runtime.text_stream`. Streaming uses these deadlines independently. Time spent processing a chunk or waiting for its callback does not consume the next chunk's idle timeout.

Retries default to zero. When enabled, the coordinator retries timeouts and connection failures. A stream can retry before its first visible chunk. After output begins, errors propagate to the caller. For `execute()`, granting tools disables generation retries to avoid repeating external actions.

Call `await ai.shutdown()` in a `finally` block. Shutdown rejects new work, waits for active requests and workers, then unloads models. Close a partially consumed stream with `aclosing` as shown above so shutdown can finish.

Catch `AxonError` from `axon` for configuration, model loading, generation, tools, streaming, and shutdown failures. For separate handling, catch `AxonTimeoutError` or `AxonConnectionError` before `AxonError`. When Axon translates an external exception, `error.__cause__` retains it for debugging. Task cancellation still propagates as `asyncio.CancelledError`.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot find `main.py` | Run `python main.py` from the folder containing `pyproject.toml`. |
| Model directory not found | Check `ai.config.instance.model_path` and the configured `source`. Pass an absolute path to `--model` to test a different location. |
| Backend is not registered | Register the backend before `create()`. Its name must match the model's `backend` setting. |
| Axon asks you to specify a model | Enable one model or pass its alias explicitly, as `await ai.execute("Hello", model="chat")`. |
| A stream stops between chunks | Check `runtime.text_stream.idle_timeout`. Slow inference can exceed the default five seconds. |

<details>
<summary>Moving an application from V1</summary>

| Previous call | V2 equivalent |
| --- | --- |
| `python -m axon.main` | `python main.py` from the repository root |
| `Axon.from_config(default_config)` | `Axon(config=...)` followed by `register_backend()` |
| `await client.start()` | `await ai.create()` |
| `await client.chat(name, session, text)` | `await ai.execute(text, model=name, session=session)` |
| `client.stream_chat(name, session, text)` | `ai.stream(text, model=name, session=session)` |

</details>

## License

Axon is distributed under the [Apache License 2.0](LICENSE). Model weights and third-party dependencies retain their own licenses.

Developed by [Anthoint](https://github.com/anthoint).
