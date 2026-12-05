# MiSync for Mac

MiSync plays local music through one or more Mac audio outputs. It can also listen to a phone and play the matching part of a local recording.

## Install the app and widget

On the Mac that has this project, its `venv-music` Python environment and Xcode, run:

```sh
./build-macos.sh --install
open "$HOME/Applications/MiSync.app"
```

The native interface requires macOS 14 or later. The installed app uses the audio engine and Python environment in this checkout. Run the installer again if you move the project.

Control-click the desktop and choose **Edit Widgets**. Search for **MiSync**, drag the widget to the desktop, then click **Done**. Open the mixer from the widget or the waveform icon in the menu bar. [Apple’s desktop widget guide](https://support.apple.com/en-nz/guide/mac-help/mchl52be5da5/mac)

## Find and play music

1. In the app, press **⌘O**. Choose an audio file or a folder of albums.
2. Search the library. Double-click a track to play it. Control-click a track and choose **Reveal in Finder** to open its location.
3. For phone sync, play the same recording on the phone. Click **Sync to phone** on the Mac and allow microphone access.

MiSync reads local tracks in place. It remembers the chosen location and watches folders for changes. It refreshes the list when playback is idle. The graphical app keeps its settings and audio fingerprints in your Library. Subscription tracks need a local audio file that MiSync can decode for matching.

## Move one sound around the room

1. In **Speakers**, click **Choose…** and select the outputs. Each selected output has its own volume and mute controls.
2. Play a track and turn on **Add shaker**. Start with a low added-layer volume, about **15–20%** motion depth and a **45-second** cycle.
3. Watch the dot in **Room mix**. The speaker markers show the distribution of the added layer. Increase **Motion depth** to hear a wider movement.

With the MacBook speakers, the shaker moves left and right. For a room effect, select separate outputs connected to speakers around you. The mixer places the numbered outputs clockwise from the left in selection order. MiSync adjusts the shaker level at each output and keeps the recording’s stereo position and timing steady. **Calibrate speakers** plays a series of chirps to measure speaker timing.

The terminal interface is also available through `./misync`. Type `/help` for its commands.
