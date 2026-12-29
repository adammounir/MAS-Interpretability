#!/bin/bash
# Read-only copy of result folders, with the SHA-256 of every file, so that a figure or a number can
# always be traced to its raw data. Nothing in results/ is changed; an archive is never overwritten.
#   bash scripts/archive_results.sh <archive name> <path under results/> [more paths]
# Writes $ARCHIVE_DIR/<name>.{sha256,tar.gz,tar.gz.sha256}. Check after a copy: sha256sum -c <name>.sha256
set -euo pipefail
cd "$(dirname "$0")/.."
DEST="${ARCHIVE_DIR:-$HOME/archives}"
NAME="$1"
shift
[ ! -e "$DEST/$NAME.tar.gz" ] || { echo "$DEST/$NAME.tar.gz exists" >&2; exit 1; }
mkdir -p "$DEST"
PATHS=("${@/#/results/}")
find "${PATHS[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > "$DEST/$NAME.sha256"
cp "$DEST/$NAME.sha256" "results/.$NAME.sha256"
tar -czf "$DEST/$NAME.tar.gz.part" "${PATHS[@]}" "results/.$NAME.sha256"
rm "results/.$NAME.sha256"
mv "$DEST/$NAME.tar.gz.part" "$DEST/$NAME.tar.gz"
(cd "$DEST" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
chmod a-w "$DEST/$NAME".*
echo "$NAME: $(wc -l < "$DEST/$NAME.sha256") files, $(du -h "$DEST/$NAME.tar.gz" | cut -f1)"
