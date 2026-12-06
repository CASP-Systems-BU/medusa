#!/bin/bash

# abort if any command fails
set -e

## Set up libOTe
echo "==== Building SecureJoin..."

mkdir -p secure-join-install

if ! cd secure-join; then
    git clone https://github.com/Visa-Research/secure-join.git
    cd secure-join
    # Latest commit from master branch
    # This file needs to change with every new commit to trigger a new build on GitHub CI
    git checkout df62f360df0c2dfb8288f8f7b99ccf3472318e87
fi

if [[ $(uname -m) == x86_64 ]]; then
    SSE_OPTION="-DENABLE_SSE=ON"
else
    SSE_OPTION="-DENABLE_SSE=OFF -DENABLE_AVX=OFF -DSECUREJOIN_ENABLE_SSE=OFF"
fi

python3 build.py -DSODIUM_MONTGOMERY=false --install=../secure-join-install \
    $SSE_OPTION

echo "==== SecureJoin installed"
