#!/bin/sh
# Apple Silicon entry point for h3mac.py. A Mac without Xcode's command line tools has no working python3 or git,
# so this brings uv (pinned release, sha256-checked) and runs h3mac.py on uv's own Python 3.12.
#   sh h3mac.sh check | setup [--accept-license] | slim [--yes] | caps | plan <manifest.json> | run <manifest.json> [--confirmed] [--profile preview|quality] | ui [--lan] | mcp
set -eu
here=$(cd "$(dirname "$0")" && pwd)
UV_VERSION=0.13.17
UV_SHA256=12d7e5283a4107716389940d8b7b9eff3e5e8152edf3cf51b26d3a7b6736b4ab
uv=$(command -v uv 2>/dev/null || true)
[ -z "$uv" ] && [ -x "$HOME/.local/bin/uv" ] && uv="$HOME/.local/bin/uv"
if [ -z "$uv" ]; then
  [ "$(uname -sm)" = "Darwin arm64" ] || { echo "h3mac: Apple Silicon only" >&2; exit 1; }
  tmp=$(mktemp -d)
  echo "installing uv $UV_VERSION -> ~/.local/bin" >&2
  curl -fsSL -o "$tmp/uv.tgz" "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz"
  echo "$UV_SHA256  $tmp/uv.tgz" | shasum -a 256 -c - >/dev/null
  tar xzf "$tmp/uv.tgz" -C "$tmp"
  mkdir -p "$HOME/.local/bin"
  cp "$tmp/uv-aarch64-apple-darwin/uv" "$tmp/uv-aarch64-apple-darwin/uvx" "$HOME/.local/bin/"
  rm -rf "$tmp"
  uv="$HOME/.local/bin/uv"
fi
PATH="$(dirname "$uv"):$PATH" exec "$uv" run --quiet --no-project --python 3.12 python -I "$here/h3mac.py" "$@"
