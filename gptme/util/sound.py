"""
Sound utility for playing audio files and system sounds.

Extracts core audio playback functionality for reuse across TTS and UI sounds.
"""

import functools
import logging
import queue
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import get_config
from ._sound_cmd import (
    is_cmd_audio_available,
    play_with_system_command_blocking,
    stop_count,
    stop_system_audio,
)
from ._sound_sounddevice import (
    convert_audio_to_float32,
    get_output_device,
    is_sounddevice_available,
    load_wav_file,
    play_with_sounddevice,
    resample_audio,
    stop_sounddevice_audio,
)
from .output_scope import detach_output

log = logging.getLogger(__name__)

# Audio playback state
audio_queue: queue.Queue[Path | tuple[Any, int] | None] = queue.Queue()
playback_thread: threading.Thread | None = None
_playback_lock = threading.Lock()
_audio_stop_lock = threading.Lock()
# One FIFO worker plays both speech buffers and best-effort WAV cues. Speech
# waits track the speech buffers themselves (keyed by id, value kept alive so
# ids stay unique), so cues queued around them never hold a speech caller.
_data_done = threading.Condition()
_pending_data: dict[int, tuple[Any, int]] = {}
_data_progress = 0  # Speech buffers finished so far; shutdown waits on progress.
# Per buffer, like the command player's timeout: a long readout queued as many
# buffers may take longer in total, but each buffer must finish within this.
_AUDIO_WAIT_TIMEOUT = 60.0
current_volume = 0.7

media_path = Path(__file__).parent.parent.parent / "media"


def is_audio_available() -> bool:
    """Check if audio playback is available via system tools or sounddevice."""
    return is_cmd_audio_available() or is_sounddevice_available()


def _prepare_audio_for_output(data: Any, sample_rate: int) -> tuple[Any, int]:
    """Prepare unscaled float32 samples at the output device's rate."""
    data = convert_audio_to_float32(data)
    _, device_rate = get_output_device()
    if sample_rate != device_rate:
        data = resample_audio(data, sample_rate, device_rate)
    return data, device_rate


def _audio_task_done(item: Path | tuple[Any, int] | None) -> None:
    """Account for playback, errors and items discarded by stop_audio."""
    global _data_progress
    audio_queue.task_done()
    if isinstance(item, tuple):
        with _data_done:
            if _pending_data.pop(id(item), None) is not None:
                _data_progress += 1
                _data_done.notify_all()


def _take_audio() -> tuple[Path | tuple[Any, int] | None, int]:
    """Dequeue and capture cancellation together, without blocking a stop on idle."""
    while True:
        # Queue has no public wait-without-get operation. Use its condition only
        # for readiness, then take the item under the same lock as stop_audio.
        with audio_queue.not_empty:
            audio_queue.not_empty.wait_for(lambda: bool(audio_queue.queue))
        with _audio_stop_lock:
            try:
                item = audio_queue.get_nowait()
            except queue.Empty:  # stop_audio may have drained it since the wait
                continue
            return item, stop_count()


def _audio_player_thread_fn() -> None:
    """Background thread for playing audio using system commands (preferred) or sounddevice (fallback)."""
    log.debug("Audio player thread started")
    while True:
        # Every successful get must be paired with task_done, including errors
        # and the shutdown sentinel, so blocking callers can finish joining.
        log.debug("Waiting for audio data...")
        item, stops = _take_audio()
        try:
            if item is None:  # Sentinel value to stop thread
                log.debug("Received stop signal")
                break

            if isinstance(item, Path):
                # Bundled cues are already WAVs. A command player can use them
                # directly, even on a minimal install without scipy or PortAudio.
                if is_cmd_audio_available() and play_with_system_command_blocking(
                    item, current_volume, stops=stops
                ):
                    continue
                if is_sounddevice_available() and (wav := load_wav_file(item)):
                    sample_rate, data = wav
                    data, sample_rate = _prepare_audio_for_output(data, sample_rate)
                    if stop_count() == stops:
                        play_with_sounddevice(
                            data, sample_rate, current_volume, stops=stops
                        )
                else:
                    log.warning("Could not play WAV file: %s", item)
                continue

            data, sample_rate = item

            # Playback backends apply current_volume; keep samples unscaled here.
            log.debug(
                f"Playing audio: shape={data.shape}, sr={sample_rate}, vol={current_volume}"
            )

            # First try to save as temp file and play with system commands
            success = False
            if is_cmd_audio_available():
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav", delete=False
                    ) as tmp_file:
                        tmp_path = Path(tmp_file.name)

                        # Convert and save to temp WAV file
                        if is_sounddevice_available():
                            data_converted = convert_audio_to_float32(data)
                            data_int16 = (data_converted * 32767).astype("int16")
                        else:
                            # Fallback conversion without numpy
                            data_int16 = data

                        # Save WAV file (requires scipy)
                        if is_sounddevice_available():
                            import scipy.io.wavfile as wavfile

                            wavfile.write(tmp_path, sample_rate, data_int16)

                            # Try to play with system commands
                            if play_with_system_command_blocking(
                                tmp_path, current_volume, stops=stops
                            ):
                                success = True

                except Exception as e:
                    log.debug(f"System command playback failed: {e}")
                finally:
                    if tmp_path is not None:
                        try:
                            tmp_path.unlink(missing_ok=True)
                        except OSError:
                            pass

            # Fall back to sounddevice if system commands failed
            stopped = stop_count() != stops
            if not success and not stopped and is_sounddevice_available():
                log.debug("System audio players failed, falling back to sounddevice")
                try:
                    play_with_sounddevice(
                        data, sample_rate, current_volume, stops=stops
                    )
                except Exception as e:
                    log.error(f"sounddevice playback error: {e}")

        except Exception as e:
            log.error(f"Error in audio playback thread: {e}")
        finally:
            _audio_task_done(item)


def ensure_playback_thread() -> None:
    """Keep a single playback worker even when several tools finish together."""
    global playback_thread

    with _playback_lock:
        if playback_thread is None or not playback_thread.is_alive():
            playback_thread = threading.Thread(
                target=_audio_player_thread_fn, daemon=True
            )
            detach_output(playback_thread)  # one player for all conversations
            playback_thread.start()


def set_volume(volume: float):
    """Set the volume for audio playback (0.0 to 1.0)."""
    global current_volume
    current_volume = max(0.0, min(1.0, volume))
    log.debug(f"Audio volume set to {current_volume:.2f}")


def stop_audio():
    """Stop audio playback and clear queue."""
    with _audio_stop_lock:
        # Clear the queue first: when its player stops, the playback thread goes
        # on with the next item. No dequeue can capture the new count until all
        # old queued items have been discarded.
        while not audio_queue.empty():
            try:
                _audio_task_done(audio_queue.get_nowait())
            except queue.Empty:
                break

        # Stop the system audio player, if one is running
        stop_system_audio()

        # Stop sounddevice if available
        stop_sounddevice_audio()


def play_audio_data(data: Any, sample_rate: int, block: bool = False):
    """Play audio data directly (uses sounddevice as fallback).

    Args:
        data: Audio data as numpy array
        sample_rate: Sample rate of the audio
        block: If True, wait for audio to finish playing
    """
    if not is_audio_available():
        log.debug("Audio not available, skipping playback")
        return

    try:
        if is_sounddevice_available():
            try:
                data, sample_rate = _prepare_audio_for_output(data, sample_rate)
            except RuntimeError as e:
                log.error(f"Device error: {e}")
                return

        # Ensure playback thread is running
        ensure_playback_thread()

        # Register before queuing, so a fast worker can't finish it unseen.
        item = (data, sample_rate)
        with _data_done:
            _pending_data[id(item)] = item
            audio_queue.put(item)

        if block:
            # Wait for this buffer only; cues share the queue and have their
            # own player timeout, so joining the queue would wait on them too.
            # Bounded per buffer like shutdown, in case the device stalls.
            _wait_for_speech(lambda: id(item) not in _pending_data)

    except Exception as e:
        log.error(f"Failed to play audio: {e}")


def play_sound_file(file_path: Path, block: bool = False) -> None:
    """Play a sound file using the background audio system.

    Args:
        file_path: Path to the sound file
        block: If True, wait for audio to finish playing
    """
    if not file_path.exists():
        log.warning(f"Sound file not found: {file_path}")
        return

    # Always use the background thread system for consistent non-blocking behavior
    if not is_audio_available():
        log.warning("No audio playback methods available")
        return

    try:
        if file_path.suffix.lower() == ".wav":
            ensure_playback_thread()
            audio_queue.put(file_path.absolute())
            if block:
                audio_queue.join()
        elif file_path.suffix.lower() == ".mp3":
            # For MP3 files, we'd need additional libraries like pydub
            log.warning("MP3 files not directly supported, need to convert to WAV")
        else:
            log.warning(f"Unsupported audio format: {file_path.suffix}")
    except Exception as e:
        log.error(f"Failed to play sound file {file_path}: {e}")


def play_ding():
    """Play the UI ding sound."""
    log.debug("Playing ding sound")
    # Get the bell sound file from the package
    bell_path = media_path / "bell.wav"

    if bell_path.exists():
        play_sound_file(bell_path, block=False)
    else:
        log.warning(f"Bell sound file not found: {bell_path}")


def play_tool_sound(sound_type: str) -> None:
    """Queue an opt-in tool cue. Audio failures must never interrupt a tool."""
    try:
        # Check the opt-in before probing players or loading audio libraries.
        if get_config().get_env_bool("GPTME_TOOL_SOUNDS") and is_audio_available():
            play_sound_file(media_path / f"{sound_type}.wav", block=False)
    except Exception:
        log.debug("Could not play tool sound %s", sound_type, exc_info=True)


# Keep the original file names usable in other harnesses' sound hooks.
_TOOL_SOUNDS = {
    "read": "page_turn",
    "chats": "page_turn",
    "rag": "page_turn",
    "recall": "page_turn",
    "shell": "seashell_click",
    "tmux": "seashell_click",
    "screenshot": "camera_shutter",
    "vision": "camera_shutter",
    "save": "file_write",
    "append": "file_write",
    "patch": "file_write",
    "patch_many": "file_write",
    "hashline_edit": "file_write",
    "morph": "file_write",
    "memory": "file_write",
    "python": "drilling",
    "ipython": "drilling",
    "py": "drilling",
    "browser": "sawing",
    "gh": "sawing",
    "computer": "sawing",
    "subagent": "dispatch",
}


def get_tool_sound_for_tool(tool_name: str) -> str | None:
    """Return the bundled cue for a tool, or None for unmapped tools."""
    return _TOOL_SOUNDS.get(tool_name)


def play_tool_start(tool_name: str) -> None:
    """Play one cue for a direct tool or a registered IPython helper."""
    # The subagent group includes polls, waits and cancellation. Its API
    # signals a dispatch only when it actually starts a new attempt.
    if tool_name != "subagent" and (cue := get_tool_sound_for_tool(tool_name)):
        play_tool_sound(cue)


def _wait_for_speech(done: Callable[[], bool]) -> None:
    """Wait until `done()`, while queued speech keeps finishing.

    Gives up only when no speech buffer finishes within the timeout (a stalled
    device), so long readouts queued as many buffers still play out.
    """
    with _data_done:
        while not done():
            seen = _data_progress
            if not _data_done.wait_for(
                functools.partial(_speech_moved, done, seen),
                timeout=_AUDIO_WAIT_TIMEOUT,
            ):
                log.debug("Timed out waiting for audio data")
                return


def _speech_moved(done: Callable[[], bool], seen: int) -> bool:
    """True once `done()` or another speech buffer finished since `seen`."""
    return done() or _data_progress != seen


def wait_for_audio() -> None:
    """Give cues a short head start and allow pending speech to finish."""
    try:
        if not playback_thread or not playback_thread.is_alive():
            return
        # A player may stall or more tools may keep queuing cues. Never join
        # the shared queue at shutdown, even when sounddevice is installed.
        time.sleep(0.1)
        if not is_sounddevice_available():
            return
        _wait_for_speech(lambda: not _pending_data)
    except Exception as e:
        log.debug("Error waiting for audio: %s", e)


def print_bell():
    """Ring the terminal bell or play ding sound if available."""
    import sys

    # Terminal bell
    sys.stdout.write("\a")
    sys.stdout.flush()

    # Only who asked for the ding needs to hear that it can't be played
    if not get_config().get_env_bool("GPTME_DING"):
        return
    if is_audio_available():
        play_ding()
    else:
        log.info("Audio not available, skipping ding sound playback")
