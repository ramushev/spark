#!/bin/sh
# Build and install Spark from this checkout on Linux x86_64.
# Usage: sh install.sh; SPARK_DIR overrides the destination (default: ~/.local/bin).
set -eu

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || {
    echo "error: this installer supports Linux x86_64; build Spark with cargo build --release --locked on other platforms" >&2
    exit 1
}
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
dir=${SPARK_DIR:-$HOME/.local/bin}
cargo build --manifest-path "$src/Cargo.toml" --target-dir "$src/target" --release --locked
mkdir -p "$dir"
install -m 755 "$src/target/release/spark" "$dir/spark"
echo "installed $("$dir/spark" --version) to $dir/spark"
case ":$PATH:" in
    *":$dir:"*) ;;
    *) echo "note: add $dir to PATH to run spark by name" ;;
esac
echo "Start: $dir/spark serve --no-auth --gpu --open"
echo "Update: update this checkout and run this installer again."
