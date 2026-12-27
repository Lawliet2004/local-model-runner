#!/usr/bin/env bash
# Export or verify the complete local changes of each engine as one patch per engine.
#   scripts/engine_patches.sh export   write patches/full/<engine>.patch
#   scripts/engine_patches.sh check    fail if base + patch != the engine working tree
#   scripts/engine_patches.sh apply    apply to clean checkouts at the pinned base commits
# engine/ is gitignored, so patches/full/ is the only versioned copy of this work.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cmd="${1:-check}"
engines=(
    "strata 3c18849"
    "avalon 9c7ae98"
    "ik_llama.cpp 6a5d03c"
)
mkdir -p "$root/patches/full"
rc=0
for entry in "${engines[@]}"; do
    read -r name base <<<"$entry"
    repo="$root/engine/$name"
    patch="$root/patches/full/$name.patch"
    if [[ ! -d "$repo/.git" ]]; then
        echo "$name: no checkout, skipped"
        continue
    fi
    untracked="$(git -C "$repo" ls-files --others --exclude-standard)"
    if [[ -n "$untracked" ]]; then
        echo "$name: WARNING untracked files are not in the patch:" >&2
        echo "$untracked" >&2
        [[ "$cmd" == check ]] && rc=1
    fi
    case "$cmd" in
        export)
            git -C "$repo" diff --binary --full-index "$base" >"$patch"
            echo "$name: exported $(grep -c '^diff --git' "$patch") files against $base"
            ;;
        check)
            idx="$(git -C "$repo" rev-parse --absolute-git-dir)/engine-patches-check.$$"
            if (
                export GIT_INDEX_FILE="$idx"
                cd "$repo"
                git read-tree "$base" && git apply --cached "$patch" && git diff --quiet
            ); then
                echo "$name: OK, $base + patch reproduces the working tree"
            else
                echo "$name: STALE, run: scripts/engine_patches.sh export" >&2
                rc=1
            fi
            rm -f "$idx" "$idx.lock"
            ;;
        apply)
            if [[ -n "$(git -C "$repo" status --porcelain)" || "$(git -C "$repo" rev-parse HEAD)" != "$(git -C "$repo" rev-parse "$base")" ]]; then
                echo "$name: not a clean checkout of $base, skipped" >&2
                rc=1
                continue
            fi
            git -C "$repo" apply "$patch"
            echo "$name: applied"
            ;;
        *) echo "usage: $0 export|check|apply" >&2; exit 2 ;;
    esac
done
exit "$rc"
