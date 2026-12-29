#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec uv run --frozen --python 3.12 "$@"
