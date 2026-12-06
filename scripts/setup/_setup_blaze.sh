#!/bin/bash

# abort if any command fails
set -e

echo "==== Building Blaze..."

mkdir -p blaze-install

if ! cd blaze; then
    git clone https://bitbucket.org/blaze-lib/blaze.git blaze
    cd blaze
    # Pinned for reproducibility (blaze master as of Dec 2026).
    git checkout 7a9086596e7783afb3cac0394bbc55d4c8b45a80
fi

cmake -DCMAKE_INSTALL_PREFIX=../blaze-install

make install

echo "==== Blaze installed"