#!/bin/sh
# Aperture (Open). Link only to the chosen directory's shared llama.cpp libraries.
set -eu
fail() { printf '%s\n' "$*" >&2; exit 1; }
[ "$#" -eq 3 ] || fail "usage: $0 LLAMA_CPP_SOURCE RUNTIME_DIR BUILD_DIR"
source_dir=$(CDPATH= cd -P "$1" && pwd)
runtime=$(CDPATH= cd -P "$2" && pwd)
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
revision=$(git -C "$source_dir" rev-parse HEAD)
[ "$revision" = 1579b02545274244eb159d204218d8dfab37baf0 ] ||
    fail "Aperture requires a llama.cpp Git checkout at b12977 (1579b0254) and matching runtime libraries."
case $(uname -s) in
    Darwin) ext=dylib ;;
    *) ext=so ;;
esac
for lib in llama ggml ggml-base; do
    [ -f "$runtime/lib$lib.$ext" ] || fail "Missing runtime library: $runtime/lib$lib.$ext"
done
mkdir -p "$3"
"${CXX:-c++}" -std=c++17 -O2 -DLLAMA_SHARED -DGGML_SHARED \
    -I"$source_dir/include" -I"$source_dir/ggml/include" -I"$source_dir/vendor" \
    "$here/capture.cpp" "$runtime/libllama.$ext" "$runtime/libggml.$ext" \
    "$runtime/libggml-base.$ext" -Xlinker -rpath -Xlinker "$runtime" \
    -o "$3/capture"
