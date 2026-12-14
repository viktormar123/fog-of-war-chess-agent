#!/bin/sh
# Build Stockfish 19 into ./stockfish (the agent runs it as a separate UCI process).
set -eu
cd "$(dirname "$0")/.."
[ -d stockfish ] || git clone --depth 1 --branch sf_19 https://github.com/official-stockfish/Stockfish.git stockfish
cd stockfish/src
make -j4 build
echo "built $(pwd)/stockfish"
