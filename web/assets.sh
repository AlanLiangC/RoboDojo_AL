assets="${DOJO_DATA:-/inspire/dataset/robodojo/v1}/Assets"
test -d "$assets/Robots/x5"
# Use writable robot configuration directories without altering the dataset.

[[ ! -L Assets && ! -L Assets/Robots ]] || { echo "Check the existing Assets symlinks" >&2; exit 1; }
mkdir -p Assets/Robots
for path in "$assets"/*; do
    if [[ ${path##*/} != Robots ]]; then link_dataset "$path" "Assets/${path##*/}"; fi
done
for robot in x5 franka; do
    dir="Assets/Robots/$robot"
    test ! -L "$dir"
    mkdir -p "$dir"
    for path in "$assets/Robots/$robot"/*; do
        if [[ ${path##*/} != curobo.yml ]]; then link_dataset "$path" "$dir/${path##*/}"; fi
    done
    test ! -L "$dir/curobo.yml"
    sed 's|${ASSETS_PATH}|'"$ROOT"'|g' "$dir/curobo_tmp.yml" > "$dir/curobo.yml.new"
    mv "$dir/curobo.yml.new" "$dir/curobo.yml"
done
