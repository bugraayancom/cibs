<div align="center">
  <img src="assets/logo.png" alt="T.C. Cumhurbaşkanlığı İletişim Başkanlığı" width="140">

# CİBS — CİB Simultane

**Tamamen yerel çalışan anlık konuşma tanıma ve simultane çeviri**

Rust ile yazılmıştır. Apple Silicon'da MLX/Metal ile, ekran kartsız sıradan
Windows ve Linux bilgisayarlarında işlemciyle çalışır.
Hiçbir ses kaydı, transkript veya çeviri cihaz dışına çıkmaz.

</div>

---

## Veri Gizliliği

CİBS, toplantı ve görüşme içeriklerinin bulut ortamına çıkmaması gereken
kurumlar için tasarlanmıştır:

- **Tüm işlem cihaz üzerinde:** Konuşma tanıma da çeviri de bilgisayarın
  kendi işlemcisinde (Mac'te GPU'da) çalışır. Google, OpenAI, DeepL gibi hiçbir dış servise
  istek atılmaz.
- **İnternet yalnızca kurulumda gerekir:** Modeller bir kez indirildikten
  sonra sistem tamamen çevrimdışı çalışır; ağ bağlantısı kesilse bile
  çalışmaya devam eder.
- **Sunucu dışarıya kapalıdır:** Varsayılan olarak yalnızca `127.0.0.1`
  adresine bağlanır; ağdaki başka cihazlar erişemez.
- **Kayıt tutulmaz:** Canlı oturumda ses ve metin bellekte işlenir, diske
  yazılmaz. Dosya yükleme ucunda ses, çözülürken geçici bir dosyada durur ve
  hemen silinir.

## Özellikler

- Canlı mikrofon dinleme: konuştukça ekranda transkript ve seçilen dile
  **anlık çeviri** (tarayıcı arayüzü ile)
- 11 dilde konuşma tanıma (Türkçe, İngilizce, Arapça, Çince, Rusça, Almanca,
  Fransızca, İspanyolca, Japonca, Korece, ...) — otomatik dil algılama
- Yerel çeviri: Qwen3 instruct modeli aynı motorla çalışır
- Dosyadan transkripsiyon (wav/mp3/m4a/flac, `ffmpeg` üzerinden)
- OpenAI uyumlu HTTP API (`POST /v1/audio/transcriptions`)
- Python/PyTorch gerektirmez; iki adet bağımsız binary: `cibs` (CLI) ve
  `cibs-server` (web arayüzü + API)

Performans: M serisi işlemcilerde 0.6B ASR modeli gerçek zamanın çok altında
çalışır (RTF ~0.1–0.2). 4-bit kuantize çeviri modeliyle (önerilen) çeviri
gecikmesi tipik olarak 0,5–1 saniyedir; MLX kuantize checkpoint'leri
(`mlx-community/...-4bit`) doğrudan yüklenir.

## Windows / Linux (ekran kartsız) kurulum

Gerekenler: AVX2 destekli 64 bit işlemci (2015 sonrası çoğu ofis bilgisayarı),
[Rust](https://rustup.rs), CMake ve bir C++ derleyicisi (Windows'ta Visual
Studio Build Tools, Linux'ta `g++`). `ffmpeg` yalnız WAV dışındaki dosyalar ve
uçbirimden mikrofon için gerekir; tarayıcı arayüzü istemez.

```bash
# Yalın sürüm: Firefox çeviri modelleri
cargo build --release --no-default-features --features cpu
# Kesin cümleler için OPUS-MT de olsun (CTranslate2'yi derler, birkaç dakika)
cargo build --release --no-default-features --features cpu,opus
```

Windows'ta derlerken `FXTRANSLATE_REQUIRE_SIMD=1` ortam değişkenini verin:
`fxtranslate` 0.5.1, `std::aligned_alloc` işlevi olmayan derleyicide hata vermeden
yavaş çekirdeğe düşer; bu değişkenle derleme yavaşlamak yerine durur.

Modeller tek klasörde durur; model değiştirmek dosya değiştirmektir:

```
modeller/
  tanima/   konuşma tanıma, GGUF (transcribe.cpp). Dosya adı dilleri söyler:
            tr_*.gguf, en-de-fr_*.gguf, genel_*.gguf (kalan diller)
  ceviri/   Firefox çeviri modelleri: tr-en/, en-tr/, en-ar/ ... her birinde
            model.bin, lex.bin, vocab.spm (ya da srcvocab.spm + trgvocab.spm)
  ceviri-kesin/  isteğe bağlı OPUS-MT modelleri (CTranslate2): tr-en/, en-tr/.
            Kesin cümlelerin Türkçe-İngilizce ayağını çevirir; yoksa Firefox çevirir
  ikinci/   isteğe bağlı: sozcukler.txt (her satırda bir Türkçe sözcük),
            bilinen_adlar.txt (listesiz düzeltilecek yabancı adlar) ve ikinci
            dinleyişin iki modeli: oayk/, kroko/ (encoder[.int8].onnx,
            decoder.onnx, joiner[.int8].onnx, tokens.txt)
  vad/      Silero sessizlik modeli (GGUF)
  sozluk.tsv  isteğe bağlı terim ve ad sözlüğü (ilk satır: tr<sekme>en<sekme>ar)
  adlar.txt   isteğe bağlı, her toplantıda geçen adlar (her satırda bir ad; kısa
              tutun: geçmeyen yüzlerce ad tanımayı bozar)
```

Türkçe tanıma modeli kulak, söylenen "nokta"yı sık sık yutar ("iki nokta
dokuz" → "iki dokuz"). Klasöre asıl dosya yerine düzeltilmişini koyun; araç
tek bir sayıyı değiştirir ve değişikliği yazan bir not bırakır:

```bash
python3 araclar/nokta_duyur.py kulak-q8_0.gguf modeller/tanima/tr_kulak-q8_0.gguf
```

```bash
# Sunucu: konuşmacı http://127.0.0.1:8080, dinleyici http://127.0.0.1:8080/dinle?dil=en
cibs-server --models modeller
# Salondaki telefon ve bilgisayarlar dinlesin:
cibs-server --models modeller --host 0.0.0.0 --api-key <anahtar>
# Bir kaydı canlı yayınmış gibi çevir (--simulated boş beklemeleri atlar):
cibs live-file kayit.wav --from tr --to en,ar --models modeller --jsonl olaylar.jsonl
```

Toplantıya özel ad ve terimler ekrandaki **Adlar ve terimler** kutusuna
yapıştırılır (uçbirimde `--names adlar.txt`): her satırda bir ad, istenirse
karşılığıyla (`Hazine = Treasury`). Bu adlar konuşma tanımaya ipucu olur ve
çeviride korunur. Sayısı kaynakla tutmayan çeviri kırmızı bir notla işaretlenir.

İkinci dinleyiş kuruluysa biten her Türkçe cümleyi iki küçük model daha dinler
ve sözcükler oylanır: canlı modelin metni, yalnız ikisinin de aynı yerde aynı
sözcükleri duyduğu yerde değişir. Sayılar değişmez; ikisi de başka bir sayı
duyduysa satır "Sayıyı kaynak metinden denetleyin" diye işaretlenir. Satır
beklemez: önce ilk hâli çıkar, metin değişirse bir kez "düzeltildi" notuyla
değişir. Boş bellek 2 GB'ın altındaysa ya da bilgisayar canlı işe ancak
yetişiyorsa bu adım kendiliğinden atlanır; iki modelden biri ya da kitaplığı
yoksa kapalıdır, gerisi aynen çalışır. Kitaplık kurulumda bir kez indirilir:

```bash
python3 araclar/oylama_kitapligi.py linux modeller/ikinci/kutuphane   # ya da: windows, mac
```

Yarım inmiş ya da bozuk model dosyası kitaplığa verilmez: bir uyarı yazılır,
oylama kapalı kalır, gerisi sürer. Klasöre dosya boyutları da konursa onlar da
denetlenir: `cd modeller/ikinci/oayk && wc -c *.onnx tokens.txt > boyutlar.txt`
(`kroko` için de).

`--no-second-pass` tümüyle kapatır. Duyulduğu gibi yazılmış yabancı bir ad
("Kaşivazaki") `bilinen_adlar.txt` içindeki tek bir ada açıkça benziyorsa onun
yazılışını alır; toplantının ad listesi önce gelir.

Seçilen dilde anlaşılamayan söz (başka dil, gürültü) işaretlenir ve çevrilmez.
Başka dilde konuşma her zaman yakalanamaz.

**Bilinen sınırlar**

- Parti ve makam adları: çeviri modelleri "İYİ Parti", "grup başkanvekili",
  "başsavcıvekili", "kaymakamımız" gibi sözleri bilmez. Türkçeden çevirirken
  yerlerine aynı türden, bildikleri bir söz konur, İngilizcesinde asılları yazılır; "Zengin",
  "Güneş" gibi soyadlar da unvan ya da önad varsa böyle korunur. Her söz ve
  soyad listede değildir. "iyi parti" ve "emlak konut" ancak bağlam
  gösterirse parti ya da şirket sayılır; bağlam yanıltabilir.
- Yabancı adlar: ikinci dinleyişin iki küçük modeli yalnız Türkçe bilir ve
  kulak'ın duyduğu gibi yazdığı yabancı adları ("Velazkes") düzeltmez. Önceki
  sürümde bu işi büyük, çok dilli bir model yapıyordu. Sesli okunan altı temiz
  kayıtta doğru yazılan adlar Türkçede %67,3'ten %61,5'e (52 ad), İngilizce
  çeviride %71,4'ten %62,3'e (77 ad) indi; ikisi de ölçüm payının dışındadır.
  Çare, geçecek adları **Adlar ve terimler** kutusuna yazmaktır. Yanlış çıkan
  adlar önceden bilinip yazılınca aynı kayıtlarda oranlar %69,2 ve %68,8 oldu;
  bu en iyi durumdur, gerçek toplantıda adların hepsi önceden bilinmez.
- Kuşku işareti her yanlışı yakalamaz: Meclis konuşmalarında ağır yanlış
  satırların yarısından azını işaretler, işaretlediklerinin de yaklaşık üçte
  biri gerçekten yanlıştır.
- Uydurma kişi adı: çeviri modelleri "Sayın Bakanımız" gibi adsız bir unvanı
  ara sıra ünlü bir siyasetçinin adıyla çevirir. Türkçe satırda karşılığı
  olmayan ad bulunursa cümle yeniden çevrilir, o da olmazsa satır "kişi adını
  denetleyin" diye işaretlenir. Ünlü olmayan, Türkçe harf de taşımayan bir ad
  unvansız yazılırsa bu denetimden kaçabilir.
- İngilizce çeviride ülkenin adı "Türkiye" yazılır; "Turkish" ve öbür diller
  değişmez. Bu bir yazım tercihidir, çeviri doğruluğu sayılmaz.
- İkinci dinleyiş kuruluyken yaklaşık her beş Türkçe satırdan biri kesinleştikten
  sonra bir kez daha değişir; çevirisi de değişir.

## Mac kurulumu

### 1. Gereksinimler

- Apple Silicon Mac (M1–M4), macOS 14+
- [Rust](https://rustup.rs) 1.80+
- Xcode Command Line Tools ve CMake, ffmpeg:

```bash
xcode-select --install
brew install cmake ffmpeg
```

### 2. Kaynağı alın ve derleyin

```bash
git clone https://github.com/bugraayancom/cibs.git
cd cibs
cargo build --release
```

Binary'ler `target/release/cibs` ve `target/release/cibs-server` olarak
oluşur. MLX kütüphanesi (`vendor/mlx`) repoyla birlikte gelir; ek kurulum
gerekmez.

### 3. Modelleri indirin (tek seferlik)

```bash
pip install -U "huggingface_hub[cli]"   # veya: brew install huggingface-cli

mkdir -p models
# Konuşma tanıma modeli (~2 GB)
huggingface-cli download Qwen/Qwen3-ASR-0.6B --local-dir ./models/Qwen3-ASR-0.6B
# Çeviri modeli — 4-bit kuantize (~1 GB, önerilen: 5-20x daha hızlı üretim)
huggingface-cli download mlx-community/Qwen3-1.7B-4bit --local-dir ./models/Qwen3-1.7B-4bit
```

Tam hassasiyetli (bf16) çeviri modeli tercih ederseniz
`Qwen/Qwen3-1.7B` (~4 GB) de kullanılabilir; motor, `config.json` içindeki
`quantization` alanına bakarak iki formatı da otomatik tanır.

Bu adımdan sonra internet bağlantısı gerekmez.

### 4. Başlatın

```bash
./target/release/cibs-server \
  --model-dir ./models/Qwen3-ASR-0.6B \
  --translator-dir ./models/Qwen3-1.7B-4bit
```

Tarayıcıda `http://127.0.0.1:8080` adresini açın, **Dinlemeye başla**
düğmesine basın ve konuşun. Üst kutuda seçtiğiniz dile çeviri, alt kutuda
duyulan transkript anlık olarak güncellenir. İlk kullanımda macOS mikrofon
izni isteyecektir.

## Komut satırı (CLI)

```bash
# Dosyadan transkripsiyon
./target/release/cibs ./models/Qwen3-ASR-0.6B kayit.mp3

# Transkripsiyon + Türkçeye çeviri
./target/release/cibs ./models/Qwen3-ASR-0.6B kayit.mp3 \
  --translate-to tr --translator-dir ./models/Qwen3-1.7B-4bit

# Canlı mikrofon (terminalden)
./target/release/cibs ./models/Qwen3-ASR-0.6B --live \
  --translate-to tr --translator-dir ./models/Qwen3-1.7B-4bit
```

Canlı modda mevcut satır yerinde güncellenir; segment dolunca satır
sabitlenir ve altına `→ <çeviri>` yazılır. `--language tr` ile konuşma dili
sabitlenebilir, `--device N` ile mikrofon seçilebilir
(listelemek için: `ffmpeg -f avfoundation -list_devices true -i ""`).

## API

OpenAI Whisper API'si ile uyumludur; mevcut istemciler doğrudan çalışır.

- `GET /health` — durum kontrolü
- `GET /v1/models` — model listesi
- `WS /v1/live` — konuşmacı. İstemci ham PCM (16 kHz mono f32le) ve
  `{"type":"config","language":"tr","targets":["en","ar"],"names":"Ayşe Yılmaz\nHonshu"}` / `{"type":"stop"}`
  gönderir. Sunucu cümle başına olay döner: `partial` (taslak, değişebilir) ve
  `final` (`corrected` dışında değişmez); alanlar `seg`, `src`, `stable`, `lang`, `tr`, `check`
  (çeviride bulunamayan sayı uyarısı), `check_names` (çevirisinde kaynakta
  olmayan bir kişi adı kalan diller), `t_audio`, `t_wall`,
  `t_voice` (kesin cümlede son sesli an, sn). `final`, her dil hazır oldukça
  aynı `seg` ile yeniden gelir ve `tr` alanı büyür. `unsure`: söz seçilen dilde
  anlaşılamadı, çeviri gelmez. `doubtful`: Türkçe satırda yanlış duyulmuş
  olabilecek sözcükler (doluysa satır kuşkuludur, çevirisi yine gelir).
  `second_pass`: Türkçe cümlenin ikinci dinleyişi
  (`waiting`, `off`, `busy`, `no_memory`, `failed`). `corrected`: kesin
  satırın ikinci dinleyişle değişmiş hâli; bir `seg` için en çok bir kez gelir
- `WS /v1/listen?lang=en` — dinleyici; yalnız istediği dilin çevirisini alır
- `POST /v1/translate` — JSON `{"text": "...", "source": "tr", "target": "en"}` →
  `{"translation": "..."}` (`source` Firefox modellerinde zorunlu)
- `POST /v1/audio/transcriptions` — multipart form:
  - `file` (zorunlu): ses dosyası
  - `language` (isteğe bağlı): konuşma dili (`tr`, `en`, ... veya tam ad)
  - `translate_to` (isteğe bağlı): hedef çeviri dilleri, virgülle
  - `response_format`: `json` (varsayılan) | `text` | `verbose_json` | `srt` | `vtt`
  - Yükleme sınırı 1 GB'tır (`--max-upload-mb`)

```bash
curl -F file=@kayit.wav -F translate_to=tr \
  http://127.0.0.1:8080/v1/audio/transcriptions
# → {"text":"...", "translation":"..."}
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="kullanilmiyor")
with open("kayit.wav", "rb") as f:
    r = client.audio.transcriptions.create(model="cibs", file=f)
print(r.text)
```

İsteğe bağlı `--api-key <anahtar>` ile Bearer doğrulaması açılabilir; canlı
uçlar tarayıcıdan `?key=<anahtar>` ile de kabul eder.

## Mimari

```
mikrofon / dosya
  → ffmpeg (16 kHz mono PCM)
  → log-mel spektrogram (128 bant)
  → Qwen3-ASR ses kodlayıcı (Conv2D + transformer)  ┐
  → Qwen3 çözücü (GQA, KV cache) → transkript        │ MLX / Metal GPU
  → Qwen3-1.7B çeviri modeli → hedef dilde metin     ┘
```

- Ağırlıklar HuggingFace safetensors formatından doğrudan yüklenir.
- Canlı modda bir sözcük, art arda iki çözüm uzlaşınca ya da duraklama gelince
  kesinleşir; cümle, cümle sonunda ya da uzun duraklamada kapanır ve ancak o
  zaman kalıcı olarak çevrilir. Öncesinde çeviri "taslak" diye gösterilir.
  Ses yalnız kapanan cümlenin sonundan kırpılır (`src/live/policy.rs`).
- Tanıma ve çeviri ayrı iş parçacıklarında yürür. MLX eşzamanlı GPU hesabını
  kaldırmadığı için yalnız Mac'te aralarında bir kilit vardır.
- Çeviri, aynı Rust çözücü implementasyonuyla çalışan bağımsız bir Qwen3
  instruct modelidir; `--translator-dir` ile istenen boyut seçilebilir
  (0.6B hızlı / 1.7B dengeli / 4B yüksek kalite).
- 4/8-bit MLX kuantize ağırlıklar desteklenir: kuantize katmanlar
  `quantized_matmul` ile doğrudan paketlenmiş halde çalıştırılır
  (dequantize edilmez), bu da üretimi hızlandırıp belleği ~4'te 1'e indirir.

## Testler

```bash
cargo test --release
# İndirilmiş model gerektiren uçtan uca testler:
cargo test --release --test e2e_test -- --ignored --nocapture
```

## English summary

CİBS (CİB Simultane) is a fully local, real-time speech transcription and
translation tool for Apple Silicon, written in pure Rust on MLX. Audio,
transcripts, and translations never leave the device: both the Qwen3-ASR
speech model and the Qwen3 translation model run on the Mac's own GPU, the
bundled server binds to localhost only, and the network is needed just once
to download the models. Build with `cargo build --release`, download the two
models from HuggingFace, start `cibs-server`, and open
`http://127.0.0.1:8080` in a browser.

## Lisans

MIT veya Apache-2.0 (dilediğinizi seçebilirsiniz). Ayrıntılar için
[LICENSE-MIT](LICENSE-MIT) ve [LICENSE-APACHE](LICENSE-APACHE) dosyalarına
bakın. Model ağırlıkları (Qwen3-ASR, Qwen3) Alibaba/Qwen'in kendi
lisanslarına tabidir. İşlemci sürümünün modelleri ayrı indirilir:
OPUS-MT (Helsinki-NLP, CC-BY-4.0), Firefox çeviri modelleri (Mozilla, MPL-2.0),
Parakeet (NVIDIA, CC-BY-4.0), Cohere Transcribe (Apache-2.0),
kulak (Apache-2.0; `araclar/nokta_duyur.py` ile değiştirilen dosyanın
değiştirildiği, dağıtırken yanındaki notla belirtilmelidir),
İkinci dinleyiş: oayk/zipformer-asr-turkish-v2 (Apache-2.0), Kroko-ASR'nin
Türkçe topluluk modeli (Banafo, kartına göre CC-BY-SA 4.0; `ikinci/kroko/`
klasörü silinebilir), sherpa-onnx (Apache-2.0), ONNX Runtime (MIT);
`ikinci/sozcukler.txt` ve
`ikinci/bilinen_adlar.txt` wordfreq verisindendir (CC-BY-SA 4.0, değiştirilirse
aynı lisansla paylaşılır); ikincisi GeoNames kent adlarını da içerir (CC-BY 4.0).
Ülke ve şehir adlarının çoğu Unicode CLDR verisindendir (Unicode License v3).
`src/live/yerler.tsv`'deki il, ilçe, coğrafya, kurum ve kısaltmalar Wikidata
(CC0), Unicode CLDR ve turkey-neighbourhoods (MIT) verisindendir.
Dağıtırken bu adlar anılmalıdır.
