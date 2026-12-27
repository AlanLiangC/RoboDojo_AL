#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$ROOT"
exec "$R/web/bin/python" -m web.service start "$@"
