from gptme.util.ca_bundle import use_certifi_without_system_store
from gptme.util.frozen_env import restore_user_env_if_frozen

# Before the server imports anything that may start a program.
restore_user_env_if_frozen()

# Before any TLS client exists: httpx2 reads SSL_CERT_FILE when it builds a context.
use_certifi_without_system_store()

from gptme.server.cli import main

if __name__ == "__main__":
    main()
