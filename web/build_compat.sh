#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
layer="$R/kit107/vulkan/implicit_layer.d"
mkdir -p "$layer"
g++ -Wall -O2 -fPIC -shared -Wl,-Bsymbolic "$ROOT/web/kit_limits.cpp" -o "$layer/limits.so.tmp"
mv "$layer/limits.so.tmp" "$layer/limits.so"
cat > "$layer/kit.json" <<'LAYER'
{
    "file_format_version": "1.1.2",
    "layer": {
        "name": "VK_LAYER_LOCAL_kit_limits",
        "type": "GLOBAL",
        "library_path": "./limits.so",
        "api_version": "1.3.0",
        "implementation_version": "1",
        "description": "Isaac Sim 5.1 allocation size compatibility",
        "disable_environment": {"DISABLE_KIT_LAYER": "1"}
    }
}
LAYER
