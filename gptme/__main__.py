import sys

try:
    from gptme.cli.main import entrypoint
except KeyboardInterrupt:
    print("\nInterrupted during startup.", file=sys.stderr)
    sys.exit(130)  # Standard exit code for SIGINT

if __name__ == "__main__":
    try:
        entrypoint()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
