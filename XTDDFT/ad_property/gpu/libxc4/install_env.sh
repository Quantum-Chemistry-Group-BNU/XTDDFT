#!/usr/bin/env bash
# Install the tested CUDA extension into an existing GPU4PySCF 1.9.4 environment.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
: "${CONDA_PREFIX:?Activate the target environment}"
: "${LIBXC4_CPU:?Set the path to CPU Libxc 7.2.2 with SONAME libxc.so}"
: "${LIBXC4_CUDA:?Set the path to CUDA Libxc 7.2.2}"
site=$("$CONDA_PREFIX/bin/python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cd "$site"
test -f gpu4pyscf/dft/libxc.py && test -f pyscf/lib/deps/lib/libxc.so
test ! -e gpu4pyscf/dft/libxc4.py && test ! -e gpu4pyscf/lib/libxc4.so || {
    echo "CUDA extension already installed" >&2
    exit 1
}
"$CONDA_PREFIX/bin/python" -I - "$LIBXC4_CPU" "$LIBXC4_CUDA" <<'PY'
import sys, ctypes as c
import importlib.metadata as md
if md.version('gpu4pyscf-cuda12x') != '1.9.4':
    raise RuntimeError('This patch was checked against GPU4PySCF 1.9.4')
for path, device in zip(sys.argv[1:], (False, True)):
    lib = c.CDLL(path)
    lib.xc_version_string.restype = c.c_char_p
    if lib.xc_version_string() != b"7.2.2" or bool(lib.xc_func_info_get_default_flags() & (1<<18)) != device:
        raise RuntimeError(f'Unexpected version or backend for {path}')
    lib.xc_func_alloc.restype = c.c_void_p
    lib.xc_func_get_info.restype = c.c_void_p
    if not device:
        h = c.c_void_p(lib.xc_func_alloc())
        if lib.xc_func_init(h,406,2) or not lib.xc_func_info_get_flags(c.c_void_p(lib.xc_func_get_info(h))) & 16:
            raise RuntimeError('Need a CPU library with Lxc support')
        lib.xc_func_end(h)
        lib.xc_func_free(h)
PY
readelf -d "$LIBXC4_CPU" | grep 'SONAME.*\[libxc.so\]'
backup=$(mktemp -d "$CONDA_PREFIX/xc4-backup.XXXXXXXX")
echo "Backup $backup"
files=(gpu4pyscf/dft/numint.py gpu4pyscf/dft/libxc.py pyscf/lib/deps/lib/libxc.so)
for f in "${files[@]}"; do
    test -f "$f" && test ! -L "$f"
    cp -p --parents "$f" "$backup/"
done
stage=$(mktemp -d "$CONDA_PREFIX/xc4-stage.XXXXXXXX")
cp -p --parents "${files[@]:0:2}" "$stage/"
(cd "$stage/gpu4pyscf" && git apply --check "$here/gpu4pyscf.patch" && git apply "$here/gpu4pyscf.patch")
mkdir -p "$stage/gpu4pyscf/lib" "$stage/pyscf/lib/deps/lib"
cp "$here/libxc4.py" "$stage/gpu4pyscf/dft/libxc4.py"
cp "$LIBXC4_CPU" "$stage/pyscf/lib/deps/lib/libxc.so"
cp "$LIBXC4_CUDA" "$stage/gpu4pyscf/lib/libxc4.so"
# Replace complete files, never truncate a loaded shared library.
for f in gpu4pyscf/lib/libxc4.so gpu4pyscf/dft/libxc4.py "${files[@]}"; do
    mv "$stage/$f" "$f"
done
sha256sum gpu4pyscf/lib/libxc4.so gpu4pyscf/dft/libxc4.py "${files[@]}" | tee "$backup/installed.sha256"
"$CONDA_PREFIX/bin/python" -I -c 'from pyscf.dft import libxc; print(libxc.libxc_version()); assert libxc.max_deriv_order("PBE0") == 4'
"$CONDA_PREFIX/bin/python" -I -m pip check
