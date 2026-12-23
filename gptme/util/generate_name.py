import random
import re

# Name generation lists
actions = [
    "running",
    "jumping",
    "walking",
    "skipping",
    "hopping",
    "flying",
    "swimming",
    "crawling",
    "sneaking",
    "sprinting",
    "climbing",
    "dancing",
    "singing",
    "laughing",
]
adjectives = [
    "funny",
    "happy",
    "sad",
    "angry",
    "silly",
    "crazy",
    "sneaky",
    "sleepy",
    "hungry",
    # colors
    "red",
    "blue",
    "green",
    "pink",
    "purple",
    "yellow",
    "orange",
]
nouns = [
    "cat",
    "dog",
    "rat",
    "mouse",
    "fish",
    "elephant",
    "dinosaur",
    # birds
    "bird",
    "pelican",
    # fictional
    "dragon",
    "unicorn",
    "mermaid",
    "monster",
    "alien",
    "robot",
    # sea creatures
    "whale",
    "shark",
    "walrus",
    "octopus",
    "squid",
    "jellyfish",
    "starfish",
    "penguin",
    "seal",
]


def generate_name():
    action = random.choice(actions)
    adjective = random.choice(adjectives)
    noun = random.choice(nouns)
    return f"{action}-{adjective}-{noun}"


def is_generated_name(name: str) -> bool:
    """Check whether a name has the action-adjective-noun form of generate_name."""
    parts = name.split("-")
    return (
        len(parts) == 3
        and parts[0] in actions
        and parts[1] in adjectives
        and parts[2] in nouns
    )


def display_name_from_id(conv_id: str) -> str:
    """Name to show for a conversation that has none.

    ``2026-12-19-dancing-blue-walrus`` becomes ``Dancing Blue Walrus``. IDs that
    weren't generated (chosen names, old ``chat-<timestamp>`` IDs) are unchanged.
    """
    match = re.fullmatch(
        r"\d{4}-\d{2}-\d{2}-([a-z]+-[a-z]+-[a-z]+)(?:-[a-f0-9]{32})?(-\d+)?",
        conv_id,
    )
    if not match or not is_generated_name(match[1]):
        return conv_id
    return (match[1] + (match[2] or "")).replace("-", " ").title()
