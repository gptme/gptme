# Felt recording sources

These three brief excerpts are from Freesound recordings released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Each title
links to the recording and its license, checked 2026-12-15. The downloads
are the high-quality previews linked from those pages.

| Source file | Recording | Preview | Start frame | Frame count |
| --- | --- | --- | ---: | ---: |
| `book.wav` | [Page turns and book close/open](https://freesound.org/people/exterminat/sounds/164806/) by exterminat | [164806_1460963-hq.mp3](https://cdn.freesound.org/previews/164/164806_1460963-hq.mp3) | 176841 | 19404 |
| `pencil.wav` | [Scribble](https://freesound.org/people/Tomoyo%20Ichijouji/sounds/211247/) by Tomoyo Ichijouji | [211247_1506161-hq.mp3](https://cdn.freesound.org/previews/211/211247_1506161-hq.mp3) | 31311 | 17111 |
| `shutter.wav` | [Camera Shutter](https://freesound.org/people/roachpowder/sounds/170229/) by roachpowder | [170229_3133582-hq.mp3](https://cdn.freesound.org/previews/170/170229_3133582-hq.mp3) | 3131 | 9349 |

## Reproducing the cuts

SHA-256 of the downloaded previews, before decoding

```text
e8fa0d01570e541c202c9e7bb9ee6740a9b20c6b2bf842bc3b07f8db09a3a5d4  164806_1460963-hq.mp3
32b12cb4aabc936d294852318771f09470674c694f269b30d0e5893ca146e2ba  211247_1506161-hq.mp3
b5c29f81b6daedb089273859ce88575549154cbe33fb13d37c12795364f95a5f  170229_3133582-hq.mp3
```

The cuts use zero-based frame offsets **after** decoding to mono PCM16 at
44.1 kHz with FFmpeg n9.0.2. To audit one, set the four variables from its
row and run this in a scratch directory.

```sh
preview=164806_1460963-hq.mp3
output=book.wav
start=176841
count=19404
ffmpeg -loglevel error -i "$preview" -f s16le -ac 1 -ar 44100 - > decoded.pcm
python3 - "$output" "$start" "$count" <<'PY'
import sys, wave
path, start, count = sys.argv[1:]
with open("decoded.pcm", "rb") as source, wave.open(path, "wb") as target:
    source.seek(2 * int(start))
    target.setparams((1, 2, 44100, 0, "NONE", ""))
    target.writeframes(source.read(2 * int(count)))
PY
```

## Rendering

[generate_sounds.py](../generate_sounds.py) uses the checked-in WAVs so
rendering works offline with just Python. Only the finished cues ship.

- A fingertip lifts a page of an old book. Gain changes bring out the edge
  before the sheet flexes and lands. The phone mix softens the upper rustle.
- A 0.5 mm mechanical pencil moves continuously across printer paper. The
  changes in pressure supply the rhythm.
- A Canon T2i shutter releases and returns. A 36 ms pause inserted 46 ms
  into the recording separates those movements even over a call.

All three get short fades, filtering, soft peak compression and level
matching. See [the media guide](../../media/README.md) for render commands.
