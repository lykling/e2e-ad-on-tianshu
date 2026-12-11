#!/bin/sh
# Copyright 2026 Pride Leong.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Download one Udacity CH2 dataset segment into data/raw/<name>/.
#
# Refuses to run with less than 20G free on the target filesystem: the
# segment plus training scratch needs real headroom (the approved
# cleanup target is >=50G; see data/README.md). The URL is passed
# explicitly so no link is hard-coded; --sha256 verifies the archive.
#
# usage: scripts/download_data.sh --name <segment> --url <url> \
#          [--sha256 <hex>] [--dest data/raw]

set -eu

usage() {
  echo "usage: $0 --name <segment> --url <download-url> [--sha256 <hex>] [--dest data/raw]" >&2
  exit 2
}

name=
url=
sha256=
dest=data/raw
while [ $# -gt 0 ]; do
  case "$1" in
    --name) name=$2; shift 2 ;;
    --url) url=$2; shift 2 ;;
    --sha256) sha256=$2; shift 2 ;;
    --dest) dest=$2; shift 2 ;;
    *) usage ;;
  esac
done
[ -n "$name" ] || usage
[ -n "$url" ] || usage

mkdir -p "$dest"
free_kb=$(df -Pk "$dest" | awk 'NR==2 {print $4}')
min_kb=$((20 * 1024 * 1024))
if [ "$free_kb" -lt "$min_kb" ]; then
  echo "error: only $((free_kb / 1024 / 1024))G free under $dest; need >=20G" >&2
  echo "       (clean up first - see data/README.md)" >&2
  exit 3
fi

# Keep the upstream basename (with its real extension) so the unpack
# case below matches; strip any query string.
base=$(basename "${url%%\?*}")
archive="$dest/$base"
echo "downloading $url"
curl -fL --retry 3 -o "$archive" "$url"

if [ -n "$sha256" ]; then
  echo "$sha256  $archive" | sha256sum -c - || { rm -f "$archive"; exit 4; }
fi

out="$dest/$name"
mkdir -p "$out"
case "$archive" in
  *.zip) unzip -q "$archive" -d "$out" && rm -f "$archive" ;;
  *.tar.gz | *.tgz) tar -xzf "$archive" -C "$out" && rm -f "$archive" ;;
  *) echo "note: unknown archive type; left at $archive" ;;
esac
echo "segment ready: $out (expect steering.csv + center/ inside; see data/README.md)"
