#!/usr/bin/env bash
# Usage: bash build.sh /path/to/libxc-7.2.2.tar.gz /path/to/new-build
set -euo pipefail
umask 077
archive=$(realpath "${1:?Libxc 7.2.2 source archive required}")
case "$archive" in
    */libxc-7.2.2.tar.gz) digest=b9adde8fd5271435eb04f5702f5932714ccde340efa7b53931da8728db02f198 ;;
    */source-7.2.2.tar.xz) digest=daa931ca462ce6e095ce683513b238e2b2e924e92e56f08f907944eee0beea5a ;;
    *) echo "Expected the upstream 7.2.2 tarball or the verified build subset" >&2; exit 1 ;;
esac
echo "$digest  $archive" | sha256sum -c -
: "${CUDA_HOME:?Set CUDA_HOME to the toolkit directory}"
command -v patchelf
mkdir "${2:?Use a fresh build directory}"
cd "$2"
tar xf "$archive"
common=(-S libxc-7.2.2 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
        -DMAXORDER=4 -DDISABLE_FHC=ON -DENABLE_FORTRAN=OFF -DBUILD_TESTING=OFF)
cmake "${common[@]}" -B cpu722 -DENABLE_CUDA=OFF -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG"
cmake --build cpu722 --target xc -j "${JOBS:-4}"
cp -L cpu722/libxc.so libxc.so
patchelf --set-soname libxc.so libxc.so
cmake "${common[@]}" -B cuda722 -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80-real \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="${CUDAHOSTCXX:-$(command -v g++)}"
cmake --build cuda722 --target xc -j "${JOBS:-4}"
sha256sum libxc.so cuda722/libxc.so
