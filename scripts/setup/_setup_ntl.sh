#!/bin/bash

# abort if any command fails
set -e

# Idempotent: skip if NTL is already installed next to the other dependencies.
if [[ -d ntl-install/include/NTL ]]; then
    echo "==== NTL already installed"
    exit 0
fi

echo "==== Building NTL..."

rm -rf ntl ntl-11.6.0 ntl-11.6.0.tar.gz
wget https://libntl.org/ntl-11.6.0.tar.gz
tar -xzf ntl-11.6.0.tar.gz
rm ntl-11.6.0.tar.gz
mv ntl-11.6.0 ntl
cd ntl/src

./configure PREFIX=../../ntl-install NTL_GMP_LIP=off
make
make install
