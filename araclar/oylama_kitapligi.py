#!/usr/bin/env python3
"""İkinci dinleyişin kitaplığını (sherpa-onnx 2.0.4) sabit bir adresten indirir.

Yalnız kurulumda çalıştırılır; program kendisi hiçbir şey indirmez. Dosyaların
SHA-256 özeti burada yazılıdır, tutmayan indirme kullanılmaz:

    python3 araclar/oylama_kitapligi.py linux modeller/ikinci/kutuphane
    python3 araclar/oylama_kitapligi.py windows paket/kutuphane

Program kitaplığı önce kendi yanındaki `kutuphane/` klasöründe, sonra
`modeller/ikinci/kutuphane/` içinde arar. sherpa-onnx Apache-2.0, içindeki ONNX
Runtime MIT lisanslıdır.
"""
import hashlib
import io
import os
import sys
import urllib.request
import zipfile

KOK = "https://files.pythonhosted.org/packages/"
PAKETLER = {
    "linux": (
        "eb/49/72fc824414b42d3f0729f9b6ed7f43c1c506b085b0f927f6217ebcbe6c02/"
        "sherpa_onnx_core-2.0.4-py3-none-manylinux2014_x86_64.whl",
        "085a997fd0d12f1b0dcc98c72dfeed8127be31d88399fb28122c524cb4585698",
        ("libonnxruntime.so", "libsherpa-onnx-c-api.so"),
    ),
    "windows": (
        "17/1c/c257f40d17c228c627961f7d65fbb2aa4397c7393cb6779b99eeb32f9947/"
        "sherpa_onnx_core-2.0.4-py3-none-win_amd64.whl",
        "c4ae7a06bedc35b52f1278c2dbddd5d33758ae0573a11357bcf87577c8502574",
        ("onnxruntime.dll", "sherpa-onnx-c-api.dll"),
    ),
    "mac": (
        "23/9b/28d6b76762ced68a3f90328b14117edece2e833f276526b4ef24a1d1197e/"
        "sherpa_onnx_core-2.0.4-py3-none-macosx_11_0_arm64.whl",
        "e5ee190b0ec1ffb00b8bacb1b4b3aed1ad6ae4d4d16b9a4f245244cfe9c18e4a",
        ("libonnxruntime.dylib", "libsherpa-onnx-c-api.dylib"),
    ),
}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in PAKETLER:
        sys.exit(f"kullanım: {sys.argv[0]} {'|'.join(PAKETLER)} KLASÖR")
    yol, ozet, dosyalar = PAKETLER[sys.argv[1]]
    with urllib.request.urlopen(KOK + yol) as yanit:
        veri = yanit.read()
    if hashlib.sha256(veri).hexdigest() != ozet:
        sys.exit("indirilen dosyanın özeti tutmuyor, kullanılmadı")
    os.makedirs(sys.argv[2], exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(veri)) as paket:
        for ad in dosyalar:
            hedef = os.path.join(sys.argv[2], ad)
            with open(hedef, "wb") as f:
                f.write(paket.read(f"sherpa_onnx/lib/{ad}"))
            print(hedef)


if __name__ == "__main__":
    main()
