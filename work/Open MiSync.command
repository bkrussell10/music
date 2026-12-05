#!/bin/zsh

# Finder opens .command files in Terminal. Shortcuts can also run this launcher.
launcher_path=${0:A}
if [[ ! -t 0 || ! -t 1 ]]; then
    exec open -a Terminal "$launcher_path"
fi

selection=$(osascript -l JavaScript <<'JXA'
ObjC.import('AppKit');

function run() {
    const app = $.NSApplication.sharedApplication;
    app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
    app.activateIgnoringOtherApps(true);

    const panel = $.NSOpenPanel.openPanel;
    panel.title = 'Open MiSync';
    panel.message = 'Choose a music file or a folder of music.';
    panel.canChooseFiles = true;
    panel.canChooseDirectories = true;
    panel.allowsMultipleSelection = false;
    panel.allowedFileTypes = ['mp3', 'flac', 'wav', 'ogg', 'aiff', 'aif', 'm4a', 'aac', 'alac'];
    const musicFolder = $.NSHomeDirectory().stringByAppendingPathComponent('Music');
    panel.directoryURL = $.NSURL.fileURLWithPathIsDirectory(musicFolder, true);
    if (panel.runModal !== $.NSModalResponseOK) return '';

    // Keep trailing newlines in filenames when the shell reads this result.
    return ObjC.unwrap(panel.URL.path) + '/';
}
JXA
) || exit $?

[[ -n "$selection" ]] || exit 0
exec "${launcher_path:h:h}/misync" "${selection%/}"
