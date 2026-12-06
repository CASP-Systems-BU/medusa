#!/bin/bash

set -e

sudo apt update
sudo apt install -y git cmake pkg-config build-essential manpages-dev gfortran \
        wget libsqlite3-0 libsqlite3-dev libsodium23 libsodium-dev \
        libopenmpi3 libopenmpi-dev openmpi-bin openmpi-common \
        python3 python3-pip libtool autoconf automake \
        dnsutils iproute2 iputils-ping libblas-dev liblapack-dev

STARTMPC_PATH="$(realpath "$(dirname "$0")/../../include/backend/nocopy_communicator/startmpc/startmpc")"
mkdir -p ~/bin
ln -sf "$STARTMPC_PATH" ~/bin/

# Transparent huge pages help CryptDough's large vectors, but this is a
# system-wide kernel setting, so it is only changed when asked for:
#   CDOUGH_ENABLE_THP=1 ./scripts/setup/setup.sh
# (to undo, write `madvise` instead of `always`). The CloudLab profile sets it.
if [[ "${CDOUGH_ENABLE_THP:-0}" == 1 ]]; then
    sudo sh -c 'echo always > /sys/kernel/mm/transparent_hugepage/enabled'
fi

# Add ~/bin to PATH if not there
if [[ ":$PATH:" != *":$HOME/bin:"* ]]; then
    echo "Adding ~/bin to PATH..."
    PATH="$HOME/bin:$PATH"
    export PATH
    
    printf '\n# Add ~/bin to PATH\nexport PATH="$HOME/bin:$PATH"\n' >> "$HOME/.bashrc"
fi
