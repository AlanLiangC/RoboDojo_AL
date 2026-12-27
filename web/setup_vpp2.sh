#!/usr/bin/env bash
# VPP2 is optional. Reuse the local PyTorch/CUDA libraries from setup_vla.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
policy="$ROOT/XPolicyLab/policy/VPP2"
rev=ed398648fac3a0d7fb1e1eb9179db9d71cf326de
archive="$R/cache/vpp2-$rev.tar.gz"
src="$policy/upstream"
[[ -x "$R/vla/bin/python" ]] || { echo "Run bash web/setup_vla.sh first" >&2; exit 1; }
if [[ ! -e "$src" ]]; then
    if [[ ! -f "$archive" ]]; then
        url="https://codeload.github.com/roboterax/video-prediction-policy-2/tar.gz/$rev"
        curl -q --noproxy '*' --proto '=https' -fsSL --connect-timeout 8 "$url" -o "$archive.part" ||
            curl -q --proto '=https' -fsSL --connect-timeout 20 --retry 2 "$url" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
    echo "c525902085b8f7032e26415b45633f811caa073b2d773babc5175d1e5bb91ec6  $archive" | sha256sum -c -
    tmp=$(mktemp -d "$R/tmp/vpp2.XXXXXXXX")
    tar -xzf "$archive" --strip-components=1 -C "$tmp"
    echo "$rev" > "$tmp/.web-revision"
    mv -T "$tmp" "$src"
fi
if [[ -f "$src/.web-revision" ]]; then
    actual=$(cat "$src/.web-revision")
else
    actual=$(git -C "$src" rev-parse HEAD)
fi
[[ "$actual" == "$rev" ]] || { echo "Expected VPP2 $rev in $src" >&2; exit 1; }
[[ -x "$R/vpp2/bin/python" ]] || uv venv "$R/vpp2" --python 3.11
site="$R/vpp2/lib/python3.11/site-packages"
printf '%s\n' "$src/src" > "$site/vpp2.pth"
printf "import site; site.addsitedir('%s')\n" "$R/vla/lib/python3.11/site-packages" >> "$site/vpp2.pth"
export NO_PROXY="${NO_PROXY},pypi.org,files.pythonhosted.org"
export no_proxy="$NO_PROXY"
uv pip install --python "$R/vpp2/bin/python" --no-deps transformers==4.49.0 tokenizers==0.21.4 numpy==1.26.4 chardet==5.2.0
"$R/vpp2/bin/python" -c 'from vpp2.policy import get_model; import vpp2.runtime, XPolicyLab.policy.VPP2.model; print("VPP2 imports OK")'
