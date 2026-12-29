#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cc -O3 -DNDEBUG -fno-semantic-interposition -fvisibility=hidden \
  $(python3.14-config --includes) fastpy.c \
  -o fastpy $(python3.14-config --embed --ldflags)
