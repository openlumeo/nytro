#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out="_nytro_launch$(/usr/bin/python3.14-config --extension-suffix)"
gcc -O3 -fPIC -shared -fvisibility=hidden -Wall -Wextra \
  $(/usr/bin/python3.14-config --includes) nytro_launch.c -o "$out" \
  $(/usr/bin/python3.14-config --ldflags)
printf '%s\n' "$out"
