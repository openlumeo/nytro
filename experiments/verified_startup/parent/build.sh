#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -DNDEBUG -Wall -Wextra -Werror -fno-strict-aliasing relay.c -o relay
