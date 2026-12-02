#!/usr/bin/env bash
# Builds the Boost libraries Maestro links into <prefix>, unless they are there
# already, so a cached prefix is reused.
#
#   install_boost.sh --print                       print the Boost version
#   install_boost.sh <prefix> [--with-<library>...] build into <prefix>, plus extra libraries
set -euo pipefail

version=1.90.0

if [ "${1:-}" = "--print" ]; then
    echo "$version"
    exit 0
fi

prefix="${1:?usage: install_boost.sh --print | <prefix> [--with-<library>...]}"
shift
if [ -f "$prefix/lib/cmake/Boost-$version/BoostConfig.cmake" ]; then
    echo "Boost $version already in $prefix"
    exit 0
fi

source_dir="boost_${version//./_}"
work="$(mktemp -d)"
curl -sSfL --retry 5 "https://archives.boost.io/release/$version/source/$source_dir.tar.gz" | tar -xz -C "$work"
cd "$work/$source_dir"
./bootstrap.sh --prefix="$prefix"
./b2 -j"$(getconf _NPROCESSORS_ONLN)" -d0 --with-program_options --with-json --with-container --with-serialization "$@" install
rm -rf "$work"
