#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
source tools/env.sh
exec "$SIM_PY" -Bu -m experiments.models.run "$@"
