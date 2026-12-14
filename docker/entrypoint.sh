#!/bin/sh
set -eu

SEED=/opt/seed
DATA=/app/data

if ! cmp -s "$SEED/.stamp" "$DATA/.kb-stamp" 2>/dev/null; then
  echo "entrypoint: installing knowledge base into $DATA"
  rm -rf "$DATA/index"
  cp -R "$SEED/index" "$DATA/index"
  cp "$SEED/chunks.jsonl" "$DATA/chunks.jsonl"
  cp "$SEED/.stamp" "$DATA/.kb-stamp"
fi

exec "$@"
