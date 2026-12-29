#!/usr/bin/env python3
"""Türkçe tanıma modeli (kulak) söylenen "nokta"yı yutmasın: "iki nokta dokuz".

Model bu sözcüğü çoğu kez ikinci sırada tutar, "bir şey yazma"nın hemen
ardında. Bu araç çıktı katmanının "▁nok" parçasına ait tek bir sayısını
(joint.out.bias) 4,0 artırır ve sonucu yeni bir dosyaya yazar; başka hiçbir
baytı değiştirmez. Yalnız standart Python gerekir:

    python3 araclar/nokta_duyur.py kulak-q8_0.gguf modeller/tanima/tr_kulak-q8_0.gguf

Çıkan dosya, Apache-2.0 lisanslı modelin değiştirilmiş hâlidir; dağıtırken
bunu belirtin (dosyanın yanındaki .DEGISIKLIK.txt bu notu taşır).
"""
import hashlib
import mmap
import struct
import sys

PARCA, KATMAN, ARTIS = "▁nok", "joint.out.bias", 4.0
BASIT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Okuyucu:
    def __init__(self, veri):
        self.veri, self.yer = veri, 0

    def sayi(self, bicim):
        (v,) = struct.unpack_from("<" + bicim, self.veri, self.yer)
        self.yer += struct.calcsize("<" + bicim)
        return v

    def yazi(self):
        n = self.sayi("Q")
        self.yer += n
        return self.veri[self.yer - n : self.yer].decode("utf-8", "replace")

    def deger(self, tur):
        if tur == 8:
            return self.yazi()
        if tur == 9:
            ic, n = self.sayi("I"), self.sayi("Q")
            return [self.deger(ic) for _ in range(n)]
        return self.sayi(BASIT[tur])


def yerini_bul(veri):
    """Değişecek 32 bitlik sayının dosyadaki yeri."""
    o = Okuyucu(veri)
    if veri[:4] != b"GGUF":
        raise SystemExit("Bu bir GGUF dosyası değil.")
    o.yer = 4
    if o.sayi("I") < 2:
        raise SystemExit("Desteklenmeyen GGUF sürümü.")
    katman_sayisi, bilgi_sayisi = o.sayi("Q"), o.sayi("Q")
    bilgi = {}
    for _ in range(bilgi_sayisi):
        ad = o.yazi()
        bilgi[ad] = o.deger(o.sayi("I"))
    katmanlar = {}
    for _ in range(katman_sayisi):
        ad = o.yazi()
        boyut = [o.sayi("Q") for _ in range(o.sayi("I"))]
        katmanlar[ad] = (boyut, o.sayi("I"), o.sayi("Q"))
    hiza = bilgi.get("general.alignment", 32)
    basi = (o.yer + hiza - 1) // hiza * hiza
    parcalar = next((v for v in bilgi.values() if isinstance(v, list) and PARCA in v), None)
    if parcalar is None or KATMAN not in katmanlar:
        raise SystemExit("Beklenen model değil: kulak-q8_0.gguf verin.")
    boyut, tur, ofset = katmanlar[KATMAN]
    sira = parcalar.index(PARCA)
    if tur != 0 or len(boyut) != 1 or sira >= boyut[0]:
        raise SystemExit("Beklenen model değil: çıktı katmanı başka biçimde.")
    return basi + ofset + 4 * sira


def main():
    if len(sys.argv) != 3 or sys.argv[1] == sys.argv[2]:
        raise SystemExit(__doc__)
    girdi, cikti = sys.argv[1:]
    with open(girdi, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        yer = yerini_bul(m)
        veri = bytearray(m)
    (eski,) = struct.unpack_from("<f", veri, yer)
    if eski > ARTIS:
        raise SystemExit("Bu dosya zaten değiştirilmiş.")
    ozet = hashlib.sha256(veri).hexdigest()
    struct.pack_into("<f", veri, yer, eski + ARTIS)
    with open(cikti, "wb") as f:
        f.write(veri)
    with open(cikti + ".DEGISIKLIK.txt", "w", encoding="utf-8") as f:
        f.write(
            "Bu model dosyası değiştirilmiştir (Apache-2.0, madde 4b).\n"
            f"Asıl dosyanın SHA-256 özeti: {ozet}\n"
            f"Değişiklik: {KATMAN} katmanında \"{PARCA}\" parçasının değeri "
            f"{eski:.4f} yerine {eski + ARTIS:.4f}. Başka değişiklik yoktur.\n"
            f"Yeni dosyanın SHA-256 özeti: {hashlib.sha256(veri).hexdigest()}\n"
        )
    print(f"{yer}. bayt: {eski:.4f} -> {eski + ARTIS:.4f}")


if __name__ == "__main__":
    main()
