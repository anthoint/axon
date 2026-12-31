import asyncio

from .config import Config, config
from .conversation import Conversation
from .runtime import Axon
from .core.errors import AxonError


# Show the active configuration once at startup.
def show_startup(settings: Config) -> None:
    """main() passes the Config from axon.config."""
    if not (settings.logging.enabled and settings.logging.console):
        return

    runtime = settings.runtime
    generation = settings.generation

    print(f"\nAXON | {settings.instance.name}")
    print("-" * 36)

    for name, model in settings.models.items():
        if model.enabled:
            print(f"Model {name} ({model.backend})")

    print(f"Streaming: {'Enabled' if runtime.enable_streaming else 'Disabled'}")
    print(f"Temperature: {generation.temperature if generation.do_sample else 'Off'}")
    print(f"Max new tokens: {generation.max_new_tokens}")

    if runtime.enable_streaming:
        print(f"First token timeout: {runtime.text_stream.first_chunk_timeout:g}s")
        print(f"Idle timeout: {runtime.text_stream.idle_timeout:g}s")
    else:
        print(f"Request timeout: {runtime.request_timeout:g}s")

    print("\nCHECKPOINT DEFAULTS")
    for name, policy in settings.checkpoints.items():
        print(f"{name:<16} {policy.timeout:4g}s retries={policy.retries}")

    print("-" * 36)


# Main execution loop.
async def run(axon: Axon) -> None:
    settings = axon.config.runtime
    session = Conversation()

    while True:
        # Receive input without blocking the event loop.
        try:
            text = (await asyncio.to_thread(input, "You: ")).strip()
        except EOFError:
            break

        # Ignore empty messages.
        if not text:
            continue

        # Terminal commands.

        if text == "/exit" or text == "/quit":
            break

        if text == "/clear":
            session.clear()
            print("History cleared.")
            continue

        # Streaming uses the first-token and idle timers.
        timeout = None if settings.enable_streaming else settings.request_timeout

        # Apply the request deadline to non-streaming replies.
        try:
            async with asyncio.timeout(timeout):
                if settings.enable_streaming:
                    print("Axon: ", end="", flush=True)

                    async for chunk in axon.stream_chat("conversation", session, text):
                        print(chunk, end="", flush=True)

                    print()

                else:
                    reply = await axon.chat("conversation", session, text)
                    print(f"Axon: {reply}")

        except AxonError as error:
            print(f"\n{error}")
        except TimeoutError:
            print("\nRequest timed out.")


# Manage application lifecycle.
async def main() -> None:
    axon = Axon.from_config(config)

    try:
        await axon.start()
        show_startup(axon.config)
        await run(axon)
    finally:
        await axon.shutdown()
        print(f"Shutting down {axon.config.instance.name}.")

# Application entry point.
if __name__ == "__main__":
    asyncio.run(main())
