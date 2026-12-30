from gptme.util.frozen_env import restore_user_env_if_frozen

# Before the server imports anything that may start a program.
restore_user_env_if_frozen()

from gptme.server.cli import main

if __name__ == "__main__":
    main()
