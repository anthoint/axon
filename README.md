# Axon

**A modular, personality-independent AI orchestration framework.**

Axon is a reusable foundation for building AI-powered applications, specialized assistants, and autonomous systems. It provides the underlying infrastructure for model execution, conversation management, and asynchronous coordination while allowing developers to define their own behaviors, capabilities, and personalities.

The goal is to make building a new AI system as simple as importing Axon, configuring its environment, and extending its capabilities.

> **Status:** Early development — v0.1.0  
> The architecture and public API are subject to change.

## Philosophy

Axon is designed around five core principles.

- **Modularity** — Individual subsystems can be extended or replaced independently.
- **Reusability** — A single runtime can support multiple specialized applications.
- **Configurability** — Runtime behavior is controlled through centralized configuration.
- **Independence** — Personalities, specialized knowledge, and application-specific behavior remain separate from the core framework.
- **Efficiency** — Resources are shared, cached, and managed throughout their lifecycle.

## Features

- Local open-weight model inference
- Asynchronous model loading and execution
- Concurrent loading of multiple models
- Automatic CPU and CUDA device selection
- Model caching and resource management
- Tokenization and context management
- Independent conversation sessions
- Streaming and non-streaming responses
- Configurable generation parameters
- Checkpoint-based task coordination
- Timeouts, retries, and cancellation
- Centralized configuration and validation
- Graceful runtime shutdown
- Importable Python SDK

## Architecture

```mermaid
flowchart TD
    A[Application] --> B[Axon Runtime]
    C[Configuration] --> B

    B --> D[Coordinator]
    B --> E[Model Manager]
    B --> F[Conversation]

    D --> G[Checkpoints]
    G --> H[Timeouts and Retries]

    E --> I[Device Resolution]
    E --> J[Model Loader]
    E --> K[Tokenizer]

    F --> L[Context Management]

    J --> M[Inference]
    K --> M
    L --> M

    M --> N[Response]
    M --> O[Streaming]
```

## Requirements

- Python 3.12+
- PyTorch
- Hugging Face Transformers
- A compatible local language model
- CUDA-capable GPU (optional)

## Installation

Clone the repository.

```bash
git clone https://github.com/anthoint/axon.git
cd axon
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate the environment.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install Axon and its dependencies.

```bash
python -m pip install -e .
```

## Model Setup

Axon loads model weights locally. Model weights are excluded from the repository.

The default configuration expects a model in the following directory.

```text
instances/
└── default/
    └── weights/
        └── conversation/
            ├── config.json
            ├── model.safetensors
            ├── tokenizer.json
            └── tokenizer_config.json
```

For example, download Qwen2.5-1.5B-Instruct using the Hugging Face CLI.

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir instances/default/weights/conversation
```

Other compatible causal language models can be configured through `axon/config.py`.

Each model remains subject to its respective license.

## Quick Start

Run the interactive terminal.

```bash
python -m axon.main
```

### Terminal Commands

| Command | Description |
|---------|-------------|
| `/clear` | Clear conversation history |
| `/exit` | Shut down the runtime |
| `/quit` | Exit the application |

## Python SDK

Axon can be imported directly into another Python application.

```python
import asyncio
from axon import Axon, Conversation, default_config


async def main() -> None:
    client = Axon.from_config(default_config)
    session = Conversation()
    session.add_message("system", "Explain Python in one sentence per answer.")

    try:
        await client.start()

        reply = await client.chat("conversation", session, "What is an event loop?")
        print(reply)

        async for chunk in client.stream_chat("conversation", session, "Give me an example."):
            print(chunk, end="", flush=True)
        print()

    finally:
        await client.shutdown()


asyncio.run(main())
```

### Public Interface

| Method | Purpose |
|--------|---------|
| `Axon.from_config()` | Create a runtime from configuration |
| `start()` | Initialize startup resources |
| `generate()` | Generate text from a raw prompt |
| `stream_generate()` | Stream raw text generation |
| `chat()` | Generate a conversation-aware response |
| `stream_chat()` | Stream a conversation-aware response |
| `shutdown()` | Release runtime resources |

## Configuration

`axon/config.py` acts as the central control point for Axon.

| Configuration | Responsibility |
|---------------|----------------|
| `InstanceConfig` | Instance identity and directories |
| `ModelConfig` | Model source, backend, device, and precision |
| `GenerationConfig` | Sampling and generation behavior |
| `RuntimeConfig` | Concurrency, streaming, and request settings |
| `LoggingConfig` | Logging preferences |
| `CheckpointConfig` | Timeouts, retries, and checkpoint policies |
| `Config` | Unified runtime configuration |

Configuration objects use frozen dataclasses to provide predictable runtime settings.

Applications can create customized configurations without modifying the defaults.

```python
from dataclasses import replace
from axon import Axon, default_config

settings = replace(
    default_config,
    generation=replace(
        default_config.generation,
        temperature=0.4,
        max_new_tokens=256,
        top_p=0.9,
    ),
)

client = Axon.from_config(settings)
```

## Asynchronous Coordination

Axon uses a checkpoint-based coordination system to manage dependencies between asynchronous operations.

Each request maintains its own checkpoint state. Subsystems can complete independently while dependent operations wait for their required results.

```mermaid
flowchart LR
    A[Request] --> B[Model]
    B --> C[Context]
    C --> D[Generation]
    D --> E[Response]

    F[Checkpoint Coordinator] -.-> B
    F -.-> C
    F -.-> D
```

Checkpoint policies allow developers to configure timeouts, retries, and retry delays for individual processing stages.

## Vision

Axon aims to provide a common foundation for systems ranging from lightweight conversational assistants to complex, multi-model AI applications.

Developers should be able to build specialized intelligence by supplying their own models, tools, memory, instructions, and integrations while retaining the same underlying architecture.

One framework. Multiple applications. Independent behavior.

## License

Axon is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
Third-party dependencies and model weights retain their own licenses.

---

Developed by [Anthoint](https://github.com/anthoint).
