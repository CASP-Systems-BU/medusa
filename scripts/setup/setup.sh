#!/bin/bash

scripts_dir=$(cd "$(dirname "$0")" && pwd)

# The dependencies are built inside build/, where CMakeLists.txt looks for them
# (build/ntl-install, build/secure-join-install, build/libOTe-install, ...), so this
# works from any directory.
mkdir -p "$scripts_dir/../../build"
cd "$scripts_dir/../../build" || exit 1

$scripts_dir/_setup_required.sh
$scripts_dir/_setup_cryptotools.sh
$scripts_dir/_setup_ntl.sh
$scripts_dir/_setup_libote.sh
$scripts_dir/_setup_securejoin.sh
$scripts_dir/_setup_blaze.sh
