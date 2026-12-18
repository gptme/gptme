# Archived gptme-voice cue variants

These are the phone-call cues that `gptme-voice` has played over Twilio. They are
kept here so we can compare them with each other and with the notification sounds
in `media/*.wav` before settling on one shared sound pack. They are **not** shipped:
the wheel and sdist include only `media/*.wav`, and that pattern does not match
subdirectories.

`gptme-voice` never stored these as files; it synthesized them in
`packages/gptme-voice/src/gptme_voice/realtime/sounds.py` in gptme-contrib. Each WAV
here is the cue's 16-bit 8 kHz mono PCM, rendered from the commit named below. Over a
call it is also μ-law encoded, so the phone sounds a little rougher.

| File | Cue | Source commit | Recipe |
|------|-----|---------------|--------|
| `dispatch-v1-c4a923606.wav` | subagent dispatch, original (loud) | [gptme/gptme-contrib@c4a9236](https://github.com/gptme/gptme-contrib/commit/c4a92360686deec3e48f72625aea4000ee8ceb1f) (#1334) | 880 Hz 80 ms · 30 ms silence · 1100 Hz 80 ms, amp 0.45 |
| `timeout-v1-c4a923606.wav` | subagent timeout, original (loud) | same | 450 Hz 200 ms, amp 0.45 |
| `dispatch-v2-be41ec1f8.wav` | subagent dispatch, current | [gptme/gptme-contrib@be41ec1](https://github.com/gptme/gptme-contrib/commit/be41ec1f854a6352f7706e3c9d21f00be3a797fb) (#1778) | same tones, amp 0.12 |
| `timeout-v2-be41ec1f8.wav` | subagent timeout, current | same | 450 Hz 200 ms, amp 0.15 |
| `cancel-84ab75b5c.wav` | confirmed cancellation | [gptme/gptme-contrib@84ab75b](https://github.com/gptme/gptme-contrib/commit/84ab75b5ca39d068d4401ee813083f30f9316457) (#2491) | 700 Hz 70 ms · 20 ms · 500 Hz 70 ms, amp 0.12 |
| `read-page-flip-cdc65a539.wav` | direct tool read ("page flip") | [gptme/gptme-contrib@cdc65a5](https://github.com/gptme/gptme-contrib/commit/cdc65a5397f9e263cf056342213a7dea1320e8a5) (#3224) | noise rustle 45 ms (seed 1) · 25 ms · rustle 60 ms (seed 7), amp 0.12 |

On a call, the read cue sounded like scribbling or rapid page-flipping rather than
the `media/page_turn.wav` it was meant to evoke. That mismatch is the reason this
comparison exists.

## Audition

```sh
# one after another, archived voice cues first, then the current pack
for f in media/archive/voice-cues/*.wav media/*.wav; do echo "$f"; aplay -q "$f"; sleep 0.5; done
```

Use `afplay` on macOS. To approximate what a caller hears, play a cue through
`sox in.wav -r 8000 -e u-law out.wav`.

## Reproduce

In a gptme-contrib checkout, run
`git show <commit>:packages/gptme-voice/src/gptme_voice/realtime/sounds.py`, execute
that file, and write the named `*_CUE_PCM` bytes as a 1-channel, 16-bit WAV at the
module's `SAMPLE_RATE`. The cues are deterministic, so the bytes match exactly (the
read cue's noise is seeded).
