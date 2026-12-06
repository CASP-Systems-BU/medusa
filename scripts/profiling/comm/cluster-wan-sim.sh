#!/usr/bin/env bash

cd $(dirname $0)

CONTROL=$1

shift

# Optional netem overrides, passed straight through to wan-sim.py. They have to
# travel as argv rather than as environment variables, because the far half of
# each pair is configured over ssh, which does not carry the environment.
NETEM=()
while [[ $1 == --rate || $1 == --delay ]]
do
    NETEM+=($1 $2)
    shift 2
done

NODES=$*

me=$(hostname --short)

for n in $NODES
do
    echo $me
    ./wan-sim.py $CONTROL -H $n "${NETEM[@]}"

    # assume nodeX access node0 with same interface as it does nodeY
    scp ./wan-sim.py $n:~/
    ssh $n ./wan-sim.py $CONTROL -H $me "${NETEM[@]}"
done
