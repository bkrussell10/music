#!/bin/bash
set -euo pipefail

if [[ $# -gt 1 || (${1:-} != "" && ${1:-} != "--install") ]]; then
    echo "Usage: ./build-macos.sh [--install]" >&2
    exit 2
fi

project_root="$(cd "$(dirname "$0")" && pwd -P)"
build_dir="$project_root/build"
python_path="${MISYNC_PYTHON_PATH:-$project_root/venv-music/bin/python}"
if [[ "$python_path" != /* ]]; then
    python_path="$project_root/$python_path"
fi
if [[ ! -x "$python_path" ]] || ! "$python_path" -B -c 'import numpy, scipy, sounddevice, soundfile, yaml'; then
    echo "MiSync needs a Python environment with its audio packages." >&2
    echo "From the project folder, use these commands:" >&2
    echo "  python3 -m venv venv-music" >&2
    echo "  venv-music/bin/python -m pip install numpy scipy sounddevice soundfile pyyaml prompt_toolkit" >&2
    exit 1
fi

/usr/bin/xcodebuild -quiet -project "$project_root/native/MiSync.xcodeproj" \
    -scheme MiSync -configuration Release -destination "platform=macOS,arch=$(uname -m)" \
    -derivedDataPath "$build_dir/DerivedData" \
    "CONFIGURATION_BUILD_DIR=$build_dir/macos" \
    "MISYNC_PROJECT_ROOT=$project_root" "MISYNC_PYTHON_PATH=$python_path" \
    ONLY_ACTIVE_ARCH=YES build

product="$build_dir/macos/MiSync.app"
extension="$product/Contents/PlugIns/MiSyncWidget.appex"
/usr/bin/codesign --verify --strict "$extension"
/usr/bin/codesign --verify --deep --strict "$product"
[[ -x "$product/Contents/MacOS/MiSync" && -x "$extension/Contents/MacOS/MiSyncWidget" ]]
[[ -f "$product/Contents/Resources/MiSync.icns" ]]
[[ "$(/usr/libexec/PlistBuddy -c 'Print :NSExtension:NSExtensionPointIdentifier' "$extension/Contents/Info.plist")" == "com.apple.widgetkit-extension" ]]
echo "Built $product"

if [[ ${1:-} == "--install" ]]; then
    install_dir="$HOME/Applications"
    destination="$install_dir/MiSync.app"
    mkdir -p "$install_dir"
    if [[ -e "$destination" ]]; then
        installed_id="$(/usr/bin/plutil -extract CFBundleIdentifier raw "$destination/Contents/Info.plist" 2>/dev/null || true)"
        if [[ "$installed_id" != "org.misync.MiSync" ]]; then
            echo "A different item already uses $destination." >&2
            exit 1
        fi
    fi
    stage="$(mktemp -d "$install_dir/.MiSync-install.XXXXXX")"
    trap 'if [[ ! -e "$stage/previous.app" ]]; then rm -rf "$stage"; fi' EXIT
    /usr/bin/ditto "$product" "$stage/MiSync.app"
    /usr/bin/codesign --verify --deep --strict "$stage/MiSync.app"
    if [[ -e "$destination" ]]; then
        mv "$destination" "$stage/previous.app"
    fi
    if ! mv "$stage/MiSync.app" "$destination"; then
        if [[ -e "$stage/previous.app" ]]; then mv "$stage/previous.app" "$destination"; fi
        exit 1
    fi
    if [[ -e "$stage/previous.app" ]]; then rm -rf "$stage/previous.app"; fi
    echo "Installed $destination"
fi
