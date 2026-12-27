#!/usr/bin/env bash
# RoboDojo VPP2 joint2b_s100000, official eval release. Linux, Bash 4+, curl, coreutils, flock.
set -euo pipefail

usage() {
    cat <<'EOF'
用法  bash scripts/download_vpp2.sh [--dry-run | --verify | --probe]
  默认       直连 ModelScope，断点续传，校验通过后接入 XPolicyLab
  --dry-run  离线检查本地复用、续传量和空间，不写文件
  --verify   离线校验全部 14 个文件及适配器路径
  --probe    直连测试四个主要权重，每个只读取 1 KiB
可选环境变量 VPP2_REUSE_DIR 指定已有的 Wan 编码器目录。
EOF
}

die() { echo "错误：$*" >&2; exit 1; }
mode=${1:-download}
(( $# <= 1 )) || { usage; exit 2; }
case "$mode" in
    --help|-h) usage; exit 0 ;;
    download|--dry-run|--verify|--probe) ;;
    *) usage; exit 2 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
out="$root/checkpoints/VPP2/official"
adapter="$root/XPolicyLab/policy/VPP2"
wan=Wan2.1-I2V-14B-480P
reuse=${VPP2_REUSE_DIR:-"$root/checkpoints/shared/Wan-AI/Wan2.2-TI2V-5B"}
base=https://www.modelscope.cn/models/haodong123/VPP2/resolve/master

# Ignore proxy variables and curl startup files, including on CDN redirects.
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
direct() {
    curl -q --proxy '' --noproxy '*' --proto '=https' --proto-redir '=https' \
        --fail --location --connect-timeout 15 --speed-limit 1024 --speed-time 90 "$@" </dev/null
}

# The paths, sizes and SHA-256 values are pinned independently of the moving master URL.
# Only the paired evaluation bundle, root config and Wan encoder files are included.
inventory() {
    cat "$root/scripts/vpp2_eval.tsv"
}

if [[ $mode == --probe ]]; then
    while read -r size hash path; do
        [[ $path == *models_t5_* || $size -lt 500000000 ]] && continue
        result=$(direct -sS --range 0-1023 --max-filesize 1024 --max-time 30 \
            -o /dev/null -w '%{http_code} %{size_download}' "$base/$path")
        [[ $result == '206 1024' ]] || die "$path 分段读取异常 ($result)"
        echo "[直连成功] $path"
    done < <(inventory)
    exit 0
fi

matches() {
    local sum
    [[ -f $1 && $(stat -Lc %s -- "$1") == "$2" ]] || return 1
    sum=$(sha256sum < "$1") || return 1
    [[ ${sum%% *} == "$3" ]]
}

download_file() {
    local target=$1 url=$2 size=$3 hash=$4 part=$1.part
    local attempt current
    mkdir -p -- "$(dirname -- "$target")"
    for attempt in 1 2 3 4 5; do
        current=0
        if [[ -e $part ]]; then current=$(stat -c %s -- "$part"); fi
        if (( current < size )); then
            echo "[直连 $attempt/5] $target ($current / $size 字节)"
            # Each retry re-resolves the CDN URL and resumes from the actual partial size.
            if ! direct --progress-bar --continue-at - --max-filesize "$size" -o "$part" "$url"; then
                (( attempt < 5 )) || die "下载中断，保留 $part，重新执行即可续传"
                sleep $((attempt * 2))
                continue
            fi
        fi
        echo "[校验] $target"
        if matches "$part" "$size" "$hash"; then
            mv -T -- "$part" "$target"
            return
        fi
        # Never publish corrupt data or append indefinitely to a corrupt full-size part.
        die "校验失败。请检查并移走 $part 后重试，原文件未修改"
    done
}

if [[ $mode == download ]]; then
    [[ -f $adapter/launch_policy.py ]] || die "缺少 XPolicyLab/policy/VPP2，先初始化项目子模块"
    mkdir -p -- "$out"
    exec 9>"$out/.download.lock"
    flock -n 9 || die "已有下载任务正在运行"
    trap 'echo "下载已中断，重新执行即可续传" >&2; exit 130' INT TERM
fi

# Preflight. Never replace existing weights or follow a symlink as a partial output.
declare -A sources=()
declare -a pending=()
needed=0
reused=0
count=0
while read -r size hash path; do
    ((++count))
    relative=${path#checkpoints/}
    target="$out/$relative"
    entry="$adapter/$path"
    if [[ -e $target || -L $target ]]; then
        echo "[检查] $relative"
        matches "$target" "$size" "$hash" || die "已有文件损坏或链接失效，请检查 $target"
    elif [[ $mode == --verify ]]; then
        die "缺少 $target"
    else
        candidate="$reuse/${relative#"$wan"/}"
        if [[ $relative == "$wan/"* ]] && matches "$candidate" "$size" "$hash"; then
            sources["$relative"]=$(realpath -- "$candidate")
            reused=$((reused + size))
            echo "[复用] $relative"
        else
            part="$target.part"
            have=0
            [[ ! -L $part ]] || die "临时文件不能是软链接 $part"
            if [[ -e $part ]]; then
                [[ -f $part ]] || die "临时路径异常 $part"
                have=$(stat -c %s -- "$part")
                (( have <= size )) || die "临时文件超过预期大小 $part"
            fi
            needed=$((needed + size - have))
            echo "[待下载] $relative  $((size - have)) 字节"
        fi
        pending+=("$size $hash $path")
    fi
    if [[ $mode == --verify ]]; then
        [[ "$entry" -ef "$target" ]] || matches "$entry" "$size" "$hash" || die "适配器路径异常 $entry"
    fi
done < <(inventory)
(( count == 14 )) || die "权重清单不完整"
if [[ $mode == --verify ]]; then echo "校验通过，14 个文件及适配器路径均有效"; exit 0; fi

for name in config.json "checkpoints/$wan" checkpoints/joint2b_s100000; do
    entry="$adapter/$name"
    if [[ -e $entry || -L $entry ]]; then
        [[ $(realpath -m -- "$entry") == "$(realpath -m -- "$out/${name#checkpoints/}")" ]] ||
            die "已有其他适配器文件或目录，未覆盖 $entry"
    fi
done
available=$(df -B1 --output=avail "$root" | tail -1)
awk -v n="$needed" -v r="$reused" -v a="$available" \
    'BEGIN {printf "待下载 %.2f GB，新增复用 %.2f GB，文件系统可用 %.2f GB\n",n/1e9,r/1e9,a/1e9}'
echo "保存位置 $out"
[[ $mode == --dry-run ]] && exit 0
(( available >= needed )) || die "项目空间不足"

for row in "${pending[@]}"; do
    read -r size hash path <<< "$row"
    relative=${path#checkpoints/}
    target="$out/$relative"
    if [[ -n ${sources[$relative]:-} ]]; then
        mkdir -p -- "$(dirname -- "$target")"
        ln -sT -- "${sources[$relative]}" "$target"
    else
        download_file "$target" "$base/$path" "$size" "$hash"
    fi
done

# Use the paths expected by the upstream launcher without a duplicate checkpoint tree.
mkdir -p -- "$adapter/checkpoints"
for name in config.json "checkpoints/$wan" checkpoints/joint2b_s100000; do
    entry="$adapter/$name"
    [[ -e $entry ]] || ln -srT -- "$out/${name#checkpoints/}" "$entry"
done
echo "VPP2 joint2b_s100000 下载和校验完成"
