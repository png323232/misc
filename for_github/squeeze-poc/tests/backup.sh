#!/usr/bin/env bash
# Make a dated backup of a folder and keep only the newest few.
# Usage: backup.sh SOURCE_DIR BACKUP_DIR [HOW_MANY_TO_KEEP]
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 SOURCE_DIR BACKUP_DIR [HOW_MANY_TO_KEEP]" >&2
    exit 1
fi

source_dir="$1"
backup_dir="$2"
keep="${3:-7}"

if [ ! -d "$source_dir" ]; then
    echo "error: $source_dir is not a folder" >&2
    exit 1
fi

mkdir -p "$backup_dir"
stamp="$(date +%Y-%m-%d_%H%M%S)"
archive="$backup_dir/backup_$stamp.tar.gz"

echo "Backing up $source_dir to $archive"
tar -czf "$archive" -C "$source_dir" .

# Check that the archive can be read before removing any old ones.
if ! tar -tzf "$archive" > /dev/null; then
    echo "error: $archive is not readable, keeping old backups" >&2
    exit 1
fi

count=0
for old in $(ls -1 "$backup_dir" | grep '^backup_.*\.tar\.gz$' | sort -r); do
    count=$((count + 1))
    if [ "$count" -gt "$keep" ]; then
        echo "Removing old backup $old"
        rm -- "$backup_dir/$old"
    fi
done

echo "Done"
