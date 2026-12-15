# Hibrit 12 sonuç

Beş sanat ayarı: renk teması (5), gölgeleme (3), obje tasarımı (3), sis (3), ton (3). Model tek referans görselden
ayarları okur, motor sahneyi o tarzda yeniden çizer.

## Deney 1 (ilk test, dünya 8-10, 90 kare): REDDEDİLDİ
Ridge, DINO ort/std + renk. Ortalama %85,3, tam eşleşme %45,6 (eşik %50).

## Deney 2 (yeni test, dünya 8-10, yeni 180 kare): KABUL
Temaya koşullu ridge, bölge bazlı DINO, aynalı kare ortalaması, 1440 eğitim karesi. CV tam %61,9.
| | Tema | Gölgeleme | Tasarım | Sis | Ton | Ortalama | Tam |
|---|---|---|---|---|---|---|---|
| Genel | 97,2 | 97,2 | 86,1 | 87,2 | 91,1 | **91,8** | **67,2** |
| Liman | 98,3 | 100 | 88,3 | 93,3 | 93,3 | 94,7 | 75,0 |
| Karlı geçit | 95,0 | 100 | 95,0 | 93,3 | 91,7 | 95,0 | 78,3 |
| Maden | 98,3 | 91,7 | 75,0 | 75,0 | 88,3 | 85,7 | 48,3 |

Not: yeni test aynı üç dünyada, yeni kamera ve yeni tarzlarla yapıldı (dünyalar eğitimde hiç yok).
Zayıf nokta: karanlık Maden'de tasarım ve sis.

## Deney 3 (v3): pozlama görünümü + kenar özellikleri — KABUL (küçük kazanç)
Test3 (240 kare): yeni dünyalar (Yeraltı mezarlığı, Sera) ort %91,7 tam %69,2 (v2 %91,3 / %64,2).
Tüm test tam %63,3 (v2 %61,3). Eski test dünyalarında (8-10) v3 tam %57,5, v2 %58,3: kazanç yalnız yeni dünyalarda.
Maden hâlâ zayıf: tam %25 (sis %55, tasarım %67,5).

## Deney 5: farklı dünya referansıyla ton, tarz okuyucu kontrolcüsü — ölçüte göre KABUL ama pratikte kazanç yok
Dünya 13-14, 120 kare, 180+180 vaka.
| | Aynı dünya | Farklı dünya | Yanlış yön (farklı) |
|---|---:|---:|---:|
| Paket (H11 ton) | %92,2 (0 yanlış) | %42,8 | 22 |
| Tarz okuyucu | %53,9 (13 yanlış) | %43,3 | 10 |
Okuyucunun tek kare ton doğruluğu bu doğal karelerde %75,8 (tarz testlerinde ~%90). Karışıklık: Çöl harabesinde
nötr kareler sıcak okunuyor (7/20), Kanalizasyon'da soğuk kareler nötr okunuyor (11/20). Yani mutlak ton okuması da
dünyanın kendi malzeme rengine bağlı; sorun yöntem değil, tek kareden ayrıştırılamazlık.
Farklı dünya doğruluğundaki fark 1 vaka; anlamlı değil. Yanlış yön adımı yarıya iniyor (22 → 10) ama doğruluk
artmadığı için pakete eklenmedi. Paketin farklı dünya oranı bu yeni dünyalarda %42,8 (H11 testinde %76,7):
eski sayı iyimser çıkmış; README'deki "farklı dünya referansı güvenilir değil" uyarısı doğru ve kalmalı.

## Deney 4 (v4): eğitimde 13 dünya — KABUL
Eğitim dünya 0-12 (2040 kare), seçim 13 dünyada dünya-dışarıda CV: λ3000 w3, CV ort %92,2 tam %67,2.
Test4: hiç görülmemiş Çöl harabesi ve Kanalizasyon, 160 kare, bir kez. v3 ve v4 aynı karelerde:
| | Ortalama | Tam | Tema | Gölgeleme | Tasarım | Sis | Ton |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 (dünya 0-7) | 92,8 | 67,5 | 93,8 | 93,8 | 99,4 | 88,1 | 88,7 |
| **v4 (dünya 0-12)** | **94,5** | **75,6** | 97,5 | 95,6 | 100 | 93,1 | 86,3 |
| Çöl harabesi | 94,8 | 76,3 | 95,0 | 93,8 | 100 | 96,3 | 88,7 |
| Kanalizasyon | 94,3 | 75,0 | 100 | 97,5 | 100 | 90,0 | 83,8 |
Dünya çeşitliliği varsayımı doğrulandı. Kalan zayıflık ton: hataların 11/22'si gün batımı temasında (11/29 kare
yanlış), pastel ve noir'da 0. Kanalizasyon'da normal sis 6/25 "açık" okunuyor (kısa tünelde sis az görünüyor).
Not: ridge her ayarı ayrı çözüyordu; aynı matrisle tek çözüme geçildi (sonuç birebir aynı, ~5x hızlı).

## Deney 6 (v5): renk oranı özellikleri + 15 dünya — KABUL (küçük kazanç)
Eğitim: dünya 0-14 (2800 kare). Yeni özellik: kırpılmamış piksellerde log(R/G), log(B/G) histogramları (tüm kare +
uzak bant) ve kırpılma oranları (144 boyut). Seçim 15 dünyada CV: renk_l3000_w3, CV tam %71,1 (v4 özellikleri %69,4),
CV ton %88,6 (%86,6), gün batımında ton %77,0 (%70,6).
Test5: hiç görülmemiş Fabrika ve Bataklık, 160 kare, bir kez. v4 (paketteki) ve v5 aynı karelerde:
| | Ortalama | Tam | Tema | Gölgeleme | Tasarım | Sis | Ton | Gün batımı ton |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 | 93,1 | 70,6 | 98,8 | 98,8 | 80,0 | 97,5 | 90,6 | 85,2 |
| **v5** | **93,6** | **71,9** | 98,1 | 99,4 | 81,9 | 96,9 | 91,9 | 88,9 |
| Fabrika (v5) | 91,3 | 60,0 | 97,5 | 100 | 72,5 | 95,0 | 91,2 | |
| Bataklık (v5) | 96,0 | 83,8 | 98,8 | 98,8 | 91,2 | 98,8 | 92,5 | |
Tam eşleşme farkı 2 kare (160'ta): ölçüte göre kabul, ama anlamlılığı zayıf. Ton kazancı CV ile tutarlı.
Fabrika'da yuvarlak oyuncak 22/26 "klasik" okundu. Sebep motor: yuvarlak tasarım yalnız 6 m'den küçük kutuları küreye
çeviriyor; Fabrika'nın kolon (7 m), kiriş (11 m), bant (60 m) ve tankları (zaten silindir) değişmiyor, iki tasarım
neredeyse aynı görünüyor (onizleme_v5/tasarim_kiyas.png). Etiket bu dünyada gözlenemiyor; model hatası değil.
