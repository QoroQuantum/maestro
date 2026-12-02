#!/usr/bin/env bash
# Checks out a dependency at the revision CMakeLists.txt pins (its FetchContent
# GIT_TAG), so every build that takes it from a directory compiles what CI tests.
#
#   fetch_pinned.sh <aer|qcsim|json> --print      print the pinned revision
#   fetch_pinned.sh <aer|qcsim|json> <directory>  make <directory> a checkout of it
#
# An existing checkout is moved to the pinned revision unless it is there
# already; a directory that is not a checkout is turned into one.
set -euo pipefail

case "${1:-}" in
    aer) repository="https://github.com/QoroQuantum/qiskit-aer.git"; pattern='^[0-9a-f]{40}$' ;;
    qcsim) repository="https://github.com/QoroQuantum/QCSim.git"; pattern='^[0-9a-f]{40}$' ;;
    json) repository="https://github.com/nlohmann/json.git"; pattern='^v[0-9.]+$' ;;
    *) echo "usage: fetch_pinned.sh <aer|qcsim|json> --print | <directory>" >&2; exit 2 ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Windows checkouts may end lines with CRLF.
revision="$(awk -v repo="$repository" '{ sub(/\r$/, "") } $1 == "GIT_REPOSITORY" && $2 == repo { getline; sub(/\r$/, ""); print $2; exit }' "$root/CMakeLists.txt")"
if ! [[ "$revision" =~ $pattern ]]; then
    echo "No GIT_TAG for $repository in $root/CMakeLists.txt" >&2
    exit 1
fi

if [ "${2:-}" = "--print" ]; then
    echo "$revision"
    exit 0
fi

destination="${2:?usage: fetch_pinned.sh <aer|qcsim|json> --print | <directory>}"
current="$(git -C "$destination" rev-parse -q --verify HEAD 2>/dev/null || true)"
pinned="$(git -C "$destination" rev-parse -q --verify "$revision^{commit}" 2>/dev/null || true)"
if [ -n "$current" ] && [ "$current" = "$pinned" ]; then
    exit 0
fi
mkdir -p "$destination"
[ -d "$destination/.git" ] || git init -q "$destination"
git -C "$destination" fetch -q --depth 1 "$repository" "$revision"
git -C "$destination" checkout -q FETCH_HEAD
# A pinned tag gets a local ref, so the check above recognises the checkout next time.
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || git -C "$destination" tag -f "$revision" FETCH_HEAD
