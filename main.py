import argparse
import asyncio
from contextlib import aclosing
from pathlib import Path

from axon import Axon, AxonError, ConfigSettings, Conversation, resolve_config
from axon.core.errors import axon_errors


# Run a local chat session using the terminal's configuration overrides.
async def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local Axon chat.")
    parser.add_argument("--model", default="conversation")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()  # Command-line options for this run.

    settings: ConfigSettings = {"models": {"chat": {"source": args.model}}}  # One local chat model.

    # Keep the SDK defaults for options the caller omits.
    if args.no_stream:
        settings["runtime"] = {"enable_streaming": False}

    if args.max_new_tokens is not None:
        if args.max_new_tokens < 1:
            parser.error("--max-new-tokens must be positive.")
        settings["generation"] = {"max_new_tokens": args.max_new_tokens}

    config = resolve_config(settings, base_dir=Path(__file__).resolve().parent)  # Use the repo root for storage.

    # Load the local dependencies after parsing arguments so --help stays lightweight.
    from axon.models.local import PyTorchBackend

    ai = Axon(config=config)  # One client for the lifetime of the terminal.
    ai.register_backend("pytorch", PyTorchBackend(config.instance.model_path))

    session = Conversation()  # Shared history until /clear or exit.
    streaming = config.runtime.enable_streaming  # Includes any command-line override.

    try:
        # Show the effective settings only when console logging is enabled.
        if config.logging.enabled and config.logging.console:
            print(f"Loading {args.model} | streaming {streaming}")
            print(f"Temperature {config.generation.temperature} | "
                  f"max new tokens {config.generation.max_new_tokens}")
            for name, policy in config.checkpoints.items():
                print(f"{name}: {policy.timeout:g}s, {policy.retries} retries")

        await ai.create()
        print("/clear resets history. /exit or /quit closes chat.")

        while True:
            try:
                text = input("You: ").strip()
            except EOFError:
                break

            # Handle terminal commands before sending text to the model.
            if not text:
                continue
            elif text in ("/exit", "/quit"):
                break
            elif text == "/clear":
                session.clear()
                print("History cleared.")
                continue

            try:
                # Choose streamed output or a single completed reply.
                if streaming:
                    print("Axon: ", end="", flush=True)

                    # Close the stream if printing stops early.
                    async with aclosing(ai.stream(text, session=session)) as chunks:
                        async for chunk in chunks:
                            print(chunk, end="", flush=True)
                    print()
                else:
                    print("Axon:", await ai.execute(text, session=session))
            except AxonError as error:
                print(f"\n{error}")
    finally:
        # Release the model even when startup or a turn fails.
        await ai.shutdown()


# Start the event loop only when the script runs directly.
if __name__ == "__main__":
    try:
        with axon_errors("Terminal session"):
            asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
    except AxonError as error:
        raise SystemExit(str(error)) from error
