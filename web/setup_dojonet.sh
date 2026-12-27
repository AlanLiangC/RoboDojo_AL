#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
uv pip install --python "$R/twin/bin/python" --target "$R/netdeps" --no-deps \
    onnxruntime==1.22.1 flatbuffers==25.2.10 protobuf==5.29.5 packaging==24.2
"$R/dojo/bin/python" -m web.dojonet.construct_weights
"$R/dojo/bin/python" -m web.dojonet.build_general
"$R/dojo/bin/python" -m web.blackbox.build
"$R/dojo/bin/python" -m web.coupled.build
"$R/dojo/bin/python" -m web.adaptive.build
