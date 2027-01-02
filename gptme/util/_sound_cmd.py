"""
Command-based audio playback using system audio players like paplay and ffplay.
"""

import logging
import shutil
import subprocess
import threading
from pathlib import Path
from typing import TypedDict

log = logging.getLogger(__name__)


class AudioPlayer(TypedDict):
    cmd: str
    args: list[str]


# Available system audio players (in order of preference)
AUDIO_PLAYERS: list[AudioPlayer] = [
    {"cmd": "afplay", "args": []},  # macOS built-in
    {"cmd": "paplay", "args": []},  # PulseAudio player
    {
        "cmd": "ffplay",
        "args": ["-nodisp", "-autoexit", "-loglevel", "quiet"],
    },  # FFmpeg player
]

# The players that are running now, and how often playback was stopped.
_player_lock = threading.Lock()
_players: set[subprocess.Popen[bytes]] = set()
_stops = 0


def stop_count() -> int:
    """How often playback was stopped; it changes when a sound in work is stopped."""
    return _stops


def _run_player(cmd: list[str], stops: int) -> tuple[int, bytes] | None:
    """Run a player to its end, or return None when playback was stopped."""
    with _player_lock:
        if _stops != stops:
            return None
        process = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        _players.add(process)
    try:
        # Long enough for a long TTS output
        _, stderr = process.communicate(timeout=60)
    except BaseException:
        process.kill()
        process.communicate()
        raise
    finally:
        with _player_lock:
            _players.discard(process)
            stopped = _stops != stops
    return None if stopped else (process.returncode, stderr)


def is_cmd_audio_available() -> bool:
    """Check if audio playback is available via system command-line tools."""
    return any(shutil.which(player["cmd"]) for player in AUDIO_PLAYERS)


def play_with_system_command_blocking(
    file_path: Path, volume: float = 1.0, stops: int | None = None
) -> bool:
    """Play audio file using system commands (blocking call for background thread).

    Args:
        file_path: Path to the audio file
        volume: Volume level (0.0 to 1.0)
        stops: stop_count() from when work on this sound began, if that was earlier

    Returns:
        True if played or stopped by stop_system_audio(), False if all system
        players failed (the caller may then try another way to play it)
    """
    if stops is None:
        stops = _stops
    for player in AUDIO_PLAYERS:
        if not shutil.which(player["cmd"]):
            continue

        try:
            cmd = [player["cmd"]] + player["args"]

            # Add volume control if supported
            if player["cmd"] == "paplay" and volume != 1.0:
                # paplay uses --volume (0-65536, where 65536 = 100%)
                vol_arg = str(int(volume * 65536))
                cmd.extend(["--volume", vol_arg])
            elif player["cmd"] == "afplay" and volume != 1.0:
                # afplay uses -v (1.0 = 100%)
                cmd.extend(["-v", str(volume)])
            elif player["cmd"] == "ffplay" and volume != 1.0:
                # ffplay uses -volume (0-100)
                vol_arg = str(int(volume * 100))
                cmd.extend(["-volume", vol_arg])

            cmd.append(str(file_path))

            log.debug(f"Playing audio with {player['cmd']}: {' '.join(cmd)}")

            result = _run_player(cmd, stops)
            if result is None:
                log.debug("Audio playback was stopped")
                return True
            returncode, stderr = result
            if returncode == 0:
                log.debug(f"Successfully played audio with {player['cmd']}")
                return True
            log.debug(f"{player['cmd']} failed with return code {returncode}")
            if message := stderr.decode(errors="replace").strip():
                log.debug(f"{player['cmd']} stderr: {message}")

        except subprocess.TimeoutExpired:
            log.warning(f"Audio playback with {player['cmd']} timed out")
        except Exception as e:
            log.debug(f"Failed to play audio with {player['cmd']}: {e}")

    return False


def stop_system_audio() -> None:
    """Stop the system audio player that gptme started, and no one else's."""
    global _stops

    with _player_lock:
        _stops += 1
        for process in _players:
            process.terminate()
