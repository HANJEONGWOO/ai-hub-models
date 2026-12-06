#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Build the three offline-attention probe entry points with the same QAIRT and
# Android NDK as qnn_runner/build_android.sh. Preserve the measured executables.
set -euo pipefail
out=${1:?Usage: group_htp_attention_runner.sh STUDY_DIRECTORY}
out="$out/attention_tools"
mkdir -p "$out"
ndk=${ANDROID_NDK_ROOT:-"$HOME/android-ndk-r26c"}
sdk=${QNN_SDK_ROOT:-"$HOME/qairt/2.48.0.260626"}
src="$(dirname "$0")/qnn_runner/src"
cxx="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
for name in group-probe group-probe-grid group-probe-control; do
    flags=()
    case "$name" in
        group-probe-grid) flags=(-DGROUP_ATTENTION_RAW_QUERY) ;;
        group-probe-control) flags=(-DGROUP_ATTENTION_ARCHIVE_CONTROL) ;;
    esac
    "$cxx" --target=aarch64-linux-android31 -std=c++17 -O2 -Wall -Wextra \
        -fPIE -pie -static-libstdc++ -Wl,-z,max-page-size=16384 -I"$sdk/include/QNN" \
        "${flags[@]}" "$src/group_attention_probe.cpp" "$src/qnn_api.cpp" -ldl -llog -o "$scratch/$name"
    if [[ -e "$out/$name" ]]; then
        cmp "$scratch/$name" "$out/$name"
    else
        install -m755 "$scratch/$name" "$out/$name"
    fi
    sha256sum "$out/$name"
done
