# gptme media assets

| File | Use |
|------|-----|
| `logo.png` | Full logo (490×512) — the mascot inside the tool ring. Docs, README, social. |
| `icon.svg` | App/favicon icon, optimized for ~32×32 and below. Full-colour adaptation of the mascot from `logo.png`. |
| `icon-mono.svg` | Single-colour (`currentColor`) variant for 16×16 contexts that theme the icon — editor agent lists, the [ACP registry](https://github.com/agentclientprotocol/registry), menu bars. |
| `*.wav` | Notification sounds. |
| `archive/voice-cues/` | Archived gptme-voice phone cues, kept for comparison with the notification sounds. Not packaged. See its README. |

The small icons drop the tool ring (illegible below ~64px) and keep the robot
mascot — helmet, face plate, eyes, ear pods — which is what stays recognizable
at icon sizes. Palette is taken from `logo.png`: `#002938` navy, `#a9bdcd`
light blue-grey, white.

## Felt sounds

Turn on tool cues with `GPTME_TOOL_SOUNDS=true`. `GPTME_DING` still controls
the turn-end sound separately. To audition a clip or use it from another
harness, run `gptme-util sound list` and `gptme-util sound play page_turn`.
`sound ding` rings the terminal bell too. The old WAV names still work.

| Event | Desktop WAV stem | gptme-voice name | What to listen for |
| --- | --- | --- | --- |
| Read or search | `page_turn` | `read` | A corner lifts, the sheet sweeps over and settles |
| Write or edit | `file_write` | | One continuous pencil gesture |
| Shell | `seashell_click` | | A single dry tap |
| Screenshot or look | `camera_shutter` | `camera` | Shutter release, short pause and mirror return |
| General action | `sawing` | `action` | One hollow pluck that bends up |
| Python or test run | `drilling` | | Three rising ticks |
| Subagent starts | `dispatch` | `dispatch` | Two separated notes rising a fifth |
| Successful return | `success` | `success` | The fifth closes into a major chord |
| Explicit cancellation | `cancel` | `cancel` | Two short notes falling an octave |
| Timeout | `timeout` | `timeout` | One low sigh |
| Failure | `error` | `error` | Three muted knocks |
| Turn ends | `bell` | | A single glass bell |
| Session starts | `chime` | | Two overlapping glass notes |
| Commit, push, PR | `chime_clean_ring`, `chime_complex_ring`, `chime_improved` | | One note, a rising roll, a falling chord |

Session and git milestones come from the optional gptme-agent-events
listener. Core plays a subagent outcome when the parent consumes a queued
notification or the server accepts it. Server cues play on the machine
running gptme-server. Polling and deferred retries stay quiet until delivery.

### Regeneration

The [score and renderer](../scripts/generate_sounds.py) use only Python's
standard library. The page, pencil and shutter use short CC0 recordings.
See the [source credits, licenses and cuts](../scripts/sound_sources/README.md).
The other cues use the original MIT-licensed synthesis, with decaying mallet
strikes and filtered, seeded noise. All cues have raised-cosine fades, an RMS
target and a peak cap.

Run from the gptme root. The final command updates both repositories when
checked out side by side.

```sh
python3 scripts/generate_sounds.py
python3 scripts/generate_sounds.py --sound bell -o /tmp/bell.wav --play
python3 scripts/generate_sounds.py --voice-dir ../gptme-contrib/packages/gptme-voice/src/gptme_voice/realtime/cues
```

Desktop WAVs are mono PCM16 at 44.1 kHz. A windowed-sinc filter resamples
the phone cues to 8 kHz. The 440 ms page turn keeps a trace of high-frequency
paper detail over a softer 1.2 kHz low-pass mix to avoid rasp through μ-law.
The shutter keeps detail up to 3.25 kHz. Other cues use a 3.35 kHz cutoff.

The voice package ships its own renders, so either product can be upgraded
first. Commit the regenerated WAVs with score changes. New files under
`media/` need `git add -f`.
