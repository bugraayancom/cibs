#!/bin/bash
# Windows ikililerini (cibs.exe, cibs-server.exe) Linux'ta derler: 64 bit Windows 10/11, AVX2.
# Çıkan dosyalar yalnız Windows'un kendi DLL'lerini ister.
#
#   apt-get install mingw-w64 cmake && rustup target add x86_64-pc-windows-gnu
#   araclar/windows/derle.sh [İŞ KLASÖRÜ]        (yoksa target/windows; yaklaşık 2 GB)
#
# Ubuntu 24.04'ün mingw-w64'ü (GCC 13, posix) ile denenmiştir. İkinci dinleyişin
# iki DLL'i ayrıca indirilir: araclar/oylama_kitapligi.py windows PAKET/kutuphane
set -euo pipefail
BURASI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KAYNAK=$(cd "$BURASI/../.." && pwd)
mkdir -p "${1:-$KAYNAK/target/windows}"
IS=$(cd "${1:-$KAYNAK/target/windows}" && pwd)
case "$IS$KAYNAK" in *" "*) echo "klasör adında boşluk olmamalı" >&2; exit 1 ;; esac
HEDEF=x86_64-pc-windows-gnu
CXX=x86_64-w64-mingw32-g++-posix
KOSUT=${KOSUT:-$(nproc)}
cd "$KAYNAK"
cargo fetch --locked --target $HEDEF
REG=$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/ | head -1)
REG=${REG%/}

export CC_x86_64_pc_windows_gnu=x86_64-w64-mingw32-gcc-posix
export CXX_x86_64_pc_windows_gnu=$CXX
export AR_x86_64_pc_windows_gnu=x86_64-w64-mingw32-ar
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=$CXX
# GCC, Win64'te yığını 32 bayta hizalamaz (GCC hatası 54412): hizalı AVX
# yazmaları çöker. Birleştirici onları hizasız komuta çevirir.
# prefix-map: derleyen bilgisayarın klasör adları ikiliye girmesin.
BAYRAK="-Wa,-muse-unaligned-vector-move -ffile-prefix-map=$REG=/crates -ffile-prefix-map=$IS=/build -ffile-prefix-map=$KAYNAK=/cibs"
export CFLAGS_x86_64_pc_windows_gnu="$BAYRAK -include $BURASI/mingw_compat.h"
export CXXFLAGS_x86_64_pc_windows_gnu="$BAYRAK -include $BURASI/mingw_compat.hpp -include $BURASI/mingw_opus.h"
# .cargo/config.toml'daki AVX2 (x86-64-v3) bayrağıyla birleşir.
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-L native=$IS/stdcxx -C link-arg=-static -C strip=symbols --remap-path-prefix=$REG=/crates --remap-path-prefix=$KAYNAK=/cibs --remap-path-prefix=$IS=/build --remap-path-prefix=$(rustc --print sysroot)=/rust"
export FXTRANSLATE_REQUIRE_SIMD=1
export CARGO_TARGET_DIR=$IS/target
export CMAKE_PARALLEL=$KOSUT CMAKE_BUILD_PARALLEL_LEVEL=$KOSUT PKG_CONFIG_ALLOW_CROSS=0
export CMAKE=$BURASI/cmake.sh

derle() {
  cargo build --release --locked -j"$KOSUT" --target $HEDEF --no-default-features --features cpu,opus --bins
}

# DLL yerine durağan kitaplıklar bulunsun.
mkdir -p "$IS/stdcxx"
for a in libstdc++.a libgomp.a; do cp "$($CXX -print-file-name=$a)" "$IS/stdcxx/$a"; done

# transcribe-cpp-sys, ggml arşivlerini "ggml.a" adıyla kurar; rustc bu hedefte
# "libggml.a" arar. İlk derleme bu yüzden bağlama adımında durur; kurduğu
# dosyalar düzgün adla kopyalanır ve asıl derleme onları kullanır.
if [ ! -f "$IS/transcribe/lib/libggml.a" ]; then
  derle || true
  ARSIV=$(find "$CARGO_TARGET_DIR/$HEDEF/release/build" -path '*transcribe-cpp-sys*/out/lib/*ggml.a' | head -1)
  [ -n "$ARSIV" ] || { echo "transcribe.cpp derlenemedi" >&2; exit 1; }
  rm -rf "$IS/transcribe"
  cp -r "$(dirname "$(dirname "$ARSIV")")" "$IS/transcribe"
  rm -rf "$IS/transcribe/build"
  for a in "$IS"/transcribe/lib/ggml*.a; do [ -e "$a" ] && mv "$a" "$(dirname "$a")/lib$(basename "$a")"; done
fi
export TRANSCRIBE_DIR=$IS/transcribe

derle
ls -l "$CARGO_TARGET_DIR/$HEDEF"/release/*.exe
