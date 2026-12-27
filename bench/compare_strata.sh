#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
for i in 0 1 2; do
    names=(control adaptive persistent)
    for offset in 0 1 2; do
        name=${names[$(((offset+i)%3))]}
        opts=()
        if [[ $name != control ]]; then opts+=(--env STRATA_RAM_ADAPT=4); fi
        if [[ $name == persistent ]]; then
            opts+=(--env STRATA_COLD_OVERLAP=1 --env STRATA_REUSE_AIO=1 --exe engine/strata/engine/build-local-profile/strata)
        fi
        .venv-strata/bin/python -u bench/profile_strata.py "direct-$name" --env STRATA_UNBUFFERED_LOAD=1 --evaluate --index "$i" --set resident-budget-gib=3 "${opts[@]}"
    done
done
