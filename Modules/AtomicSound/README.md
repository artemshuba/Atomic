# Positioned sound

`AtomicSound` plays sounds from places in a scene. It is an optional product over `AtomicBase`: a host that does not
name it never compiles it. Apple's PHASE renders the result for headphones and speakers. No third-party code is
involved.

## Use it in a host

```swift
import AtomicSound

let output = SoundOutput { failure in log(failure.localizedDescription) }
output.listener.node = cameraNode

let motor = try output.makeSource(
    .stream(sampleRate: 44_100) { block in synth.fill(block[0]) },
    placement: .positioned(.inverse(reference: 2)))
motor.node = carNode
motor.play()

let music = try output.makeSource(
    .buffer(SoundBuffer(channels: [left, right], sampleRate: 44_100), loops: true), placement: .stereo)
music.play()

output.start()      // Opens the device.
// Once per frame, after the scene moved:
output.update()
```

- **Sources.** A positioned source has one channel, a stereo one has two and goes straight to the output. Create a
  fixed set and reuse it: a silent source still costs time on the audio thread.
- **Streams.** The callback runs on the audio thread. It must not allocate, wait or touch the main actor. It is
  called only while the source plays or fades out. PHASE converts the sample rate.
- **Groups.** `makeGroup` gives several sources one callback, for a synthesizer whose voices share a clock, an
  envelope or a reverb. See below.
- **Volume.** Volume and distance reach the samples as a ramp of 5 ms. A sound that starts from its beginning keeps
  its attack. `volume` may exceed 1, and the host has to keep the sum from clipping.
- **Distance.** `SoundAttenuation` takes any curve from metres to a gain. PHASE's own distance model is off, so
  nothing is attenuated twice. The gain applies before the reverb, so a distant source also excites the room less.
- **Occluders.** `makeOccluder` takes simple closed meshes and one of six materials. Sound passes through them and
  bends around their edges. See below.
- **Reverb.** `output.reverb` picks one of the system's rooms for all positioned sources. It does not follow the
  geometry of the scene. `source.reverbSend` sets how much of a source enters it
  and can change while it plays. The default is 0.1. At 1 a large room sounds like a second source.
- **Audio session.** On iOS and tvOS the host configures `AVAudioSession` and calls `start()` after an interruption.

### Sound around a wall

With an occluder between a source and the listener, `update()` works out two things: how much the material lets through,
and the shortest way around the edges. The longer the detour, the more is lost, and the high notes go first (Maekawa's
curve for sound barriers). The result makes the source itself quieter and duller and moves it towards the edge.

- There is always one sound. An earlier version played a bent copy next to PHASE's own occlusion, and every knock at an
  edge was heard twice, 11 ms apart. PHASE's occluders are not used for this reason, and because they do not let sound
  bend.
- With nothing in the way the samples are not touched. A change takes 30 ms.
- The loss applies before the reverb, so a wall also takes away the room's answer to the source. In a real hall most of
  it would stay.
- One mesh counts as convex: sound does not pass through a hole in it. Build a wall with a door from several boxes,
  and the sound comes through the door.
- The way is a string pulled tight in 24 half-planes that meet in the straight line. A way that turns around several
  corners in different planes, such as a winding corridor, is not found.
- Without an occluder for the floor the sound also bends below a wall.
- An object that is an occluder must not contain its own source: nothing bends out of a closed mesh.
- What the materials let through are rough values for usual walls.
- Looking for the ways of 24 blocked sources around one wall took 0.25 ms per frame in a release build on one Mac.
- `source.isOccluded` and `source.apparentPosition` show the result.

### A synthesizer with shared voices

```swift
let chip = try output.makeGroup(
    sampleRate: 44_100, placements: [.stereo] + Array(repeating: .positioned(.none), count: 24)
) { block in
    for frame in 0..<block.frameCount {
        let sample = synth.next()
        block[0, 0][frame] = sample.left
        block[0, 1][frame] = sample.right
        for voice in 0..<24 { block[voice + 1][frame] = sample.voices[voice] }
    }
}
chip.sources[3].position = Vector3(2, 0, -5)
chip.play()
```

- The callback runs once per cycle of the device, every 5 or 11 ms on the Mac tried, and fills all sources for the
  same frames. `frameCount` varies by a few frames. Frames are never lost or repeated between two calls.
- PHASE starts sources at slightly different times. After a start the group waits until all of them are asked, for at
  most half a second, and only then calls the callback.
- Sources are heard together to within one frame, because each has its own converter to the device's rate.
- With `.positioned(.none)` the module multiplies the samples by exactly the source's and the output's volume. Put
  gains that must follow the sample into the samples.
- A position is set on the main actor and is not tied to a sample. Give a new sound a source that has been silent
  for a moment, not the one whose tail is still heard. Keep a few more positioned sources than voices for this.

## Tests

Give every output of a test `mode: .muted`. Such an output never creates the system's renderer.
`SoundSource.render(frames:)` and `SoundGroup.render(frames:)` return the samples a device would get, with volume,
distance and occluders in them, so the passage behind a wall can be tested sample by sample. Direction and reverb
cannot be tested this way, because PHASE has no offline rendering.

## Devices and failures

`update()` watches whether the device asks for samples. After one second without a request it opens the current device
once. If that does not help, the state becomes `failed` and `onFailure` reports it once. `start()` tries again.

## Headphones and signing

| Feature | Needs |
|---|---|
| Position, occluders, reverb, a generic head | Nothing. An unsigned command-line program will do |
| Head tracking, `listener.isHeadTracked` | `com.apple.developer.coremotion.head-pose` and headphones that report the pose |
| The user's personal profile | `com.apple.developer.spatial-audio.profile-access` |
| Ignoring the Spatial Audio switch in Control Center | `AVGameBypassSystemSpatialAudio` in Info.plist |

The first two entitlements are the Head Pose and Spatial Audio Profile capabilities in Xcode. Without them the system
ignores the request and reports no error.

## Why PHASE

`AVAudioEnvironmentNode` offers the same directions and head tracking, and can render offline. PHASE takes streams
that pull their samples and gives each source its own send into the reverb, with early reflections apart from the late
reverb. Its occluders were the first reason to choose it, but the module no longer uses them. The price is that its
output can only be judged by ear. A module with simulated reflections, such as Steam Audio, can be added later: it can
filter a source's samples before PHASE and play reflections as further positioned sources. It must then leave the
rendering around the head to PHASE.
