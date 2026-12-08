"""Former quick-test entrypoint. Use the modern AgentCity CLI for experiments."""

from agents.modern_runtime import LEGACY_RUNTIME_MESSAGE


if __name__ == "__main__":
    raise SystemExit(LEGACY_RUNTIME_MESSAGE)
