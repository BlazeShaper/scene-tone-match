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

## Deney 7 (v6): yuvarlak tasarımda uzun parçalar kapsül — KABUL
Motor: yuvarlak oyuncak tasarımında en uzun kenarı >= 6 m, orta kenarı < 1,5 m kutular kapsüle döner (kolon, kiriş,
bant, kemer). Yalnız yuvarlak tasarımlı 896 eğitim karesi yeniden çizildi. Eğitim 0-14 (2800 kare), renk oranlı.
CV (15 dünya): renk oranlı tam %71,8 (oransız %69,6) -> seçildi. CV'de tasarım %94,7 (v5 %94,5): Orman %57 ve
Maden %46 tam eşleşme hâlâ zayıf; doğal yuvarlak şekiller kapsülle çözülmüyor (beklenen).
Test6: Fabrika ve Bataklık, yeni pozlar 1800-1879, 160 kare, bir kez (bu dünyalar test5'te eski tanımla kullanılmıştı).
| | Ortalama | Tam | Tema | Gölgeleme | Tasarım | Sis | Ton |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 (paket, eski tanım) | 95,6 | 81,9 | 96,9 | 99,4 | 91,9 | 99,4 | 90,6 |
| **v6** | **96,1** | **84,4** | 96,9 | 99,4 | 93,8 | 99,4 | 91,2 |
| Fabrika (v6) | 95,8 | 83,8 | 95,0 | 100 | 96,3 | 98,8 | 88,7 |
| Bataklık (v6) | 96,5 | 85,0 | 98,8 | 98,8 | 91,2 | 100 | 93,8 |
Kabul ölçütleri (ort >= %90, tam >= %70, Fabrika tasarım >= %90) geçildi. Not: kazancın çoğu motordan; eski v4 de
Fabrika tasarımını %93,8 okuyor (test5'te %72,5). Tasarım artık görünür olduğu için okunabiliyor.

## Deney 8 (v7): normal sis 0,045 — CV'de REDDEDİLDİ (test edilmedi)
Keşif (dünya 0-7): derinlik bandı sis bloğu sis doğruluğunu artırmadı (%83,4 -> %83,1). Görsel kontrol: kapalı kısa
mekânlarda açık ve normal sis neredeyse aynı (onizleme_v7/sis_eski_yeni.png). Normal sis 0,022 -> 0,045 yapıldı,
1006 normal sisli kare yeniden çizildi. 17 dünyalı CV: sis %85,5 (sis bloklu; bloksuz %84,7), v6 tanımıyla %87,6.
Dünya 0-14'te: açık<->normal karışması 206 -> 103, ama normal<->yoğun 144 -> 318 (Kütüphane'de yoğunun 45/73'ü
normal). Görünen sis miktarı sahne derinliğine bağlı; tek kareden mutlak sis seviyesi her derinlikte ayrışmıyor,
eşiği kaydırmak hatayı taşıyor. Sis tanımı geri alındı; test7 harcanmadı. Sis bloğu eklenmedi.

## Deney 9 (v6b, yayınlanan): v6 tarifi, dünya 0-16 — test7 ölçütünde REDDEDİLDİ, yine de yayınlandı
17 dünyalı CV (aynı tarif): ort %93,7, tam %72,9. Güven: margin'in en düşük %10'unda sis %52, ton %56 doğru;
ortancanın üstünde %98. %95 güven eşiği: sis margin >= 0,82 (karelerin %83'ü), ton >= 1,36 (%79), tasarım >= 0,1.
Test7: Arşiv deposu ve Kanyon, 160 kare, bir kez.
| | Ortalama | Tam | Tema | Gölgeleme | Tasarım | Sis | Ton |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 (önceki yayın) | 90,5 | 58,8 | 99,4 | 96,9 | 80,0 | 91,2 | 85,0 |
| v6 (0-14) | 91,9 | 65,0 | 99,4 | 100 | 80,6 | 93,1 | 86,3 |
| **v6b (0-16)** | **92,1** | **65,6** | 99,4 | 100 | 80,6 | 93,1 | 87,5 |
| Arşiv deposu (v6b) | 96,8 | 87,5 | 98,8 | 100 | 100 | 91,2 | 93,8 |
| Kanyon (v6b) | 87,5 | 43,8 | 100 | 100 | 61,3 | 95,0 | 81,2 |
Ölçüt (ort >= %90, tam >= %70): tam eşleşme tutmadı -> REDDEDİLDİ. Sebep Kanyon'da klasik tasarımın 31/32'sinin
"yuvarlak" okunması: dünya neredeyse tümüyle yuvarlak kayalardan oluşuyor; klasik ile yuvarlak arasındaki tek fark
küçük bir lamba kutusu (onizleme_v7/kanyon/design_organic.png). Etiket gözlenemiyor.
Yayın kararı (test sonrası, açıkça belirtilerek): v6b, önceki yayın v4'ten iki testte de iyi (test6 tam 84,4'e 81,9;
test7 65,6'ya 58,8), bu yüzden paket v6b'ye geçer; README'de ret ve sebebi yazılır.

## Deney 10: sisi gerçek derinliğe göre okumak (kâhin) — fayda yok, hat kapatıldı
Motor 3 bit düzlemiyle metrik derinlik yazar (0,25 m adım; bant maskesiyle birebir doğrulandı; derinlik.py).
Kütüphane'de görünen en uzak nokta 18 m: normal sis orada ancak %28.
Kâhin özelliği: karo kontrastının ve uzak renge uzaklığın gerçek derinliğe karşı log eğimi, derinlik dilimlerine göre
kontrast/renk profili. 15 dünya x 40 kare (egitim3 pozları), dünya-dışarıda CV, yalnız keşif:
| Özellik | Sis | Kısa dünyalar (Kütüphane, İstasyon, Mezarlık) |
|---|---:|---:|
| Sis bloğu (yerleşim bantları) | %59 | %48-55 |
| Kâhin eğim (gerçek derinlik) | %63 | %62 |
| Tam model (v6b özellikleri) | %80,8 | %68,3 |
| Tam model + kâhin eğim | %81,0 | %67,5 |
Gerçek derinlikle bile eğim tam modele katkı vermiyor: kontrastın uzaklıkla değişimi sahne dokusuna da bağlı ve DINO
özellikleri bu bilgiyi zaten taşıyor. Tahmini derinlik daha kötü olacağı için derinlik kafası eğitilmedi.
Sonuç: kısa mekânlarda sis, tek kareden bu motorda kabaca %70 civarında okunabiliyor; README'de sınır olarak kalır.

## Deney 11 (v8, yayınlanan): klasik tasarım köşeli gölgelendirme — test8 ölçütünde REDDEDİLDİ, yine de yayınlandı
Kök neden (v6b Kanyon hatası): klasik küreler 12x6 parçalı ama yumuşak gölgeli; yuvarlak tasarımdan ayırt edilmiyor.
Motor: klasik tasarım düz yüzlü gölgelendirilir (ekran türevinden yüz normali; world.gdshader flat_shade). Kutular
değişmez. 1057 klasik kare yeniden çizildi. Eğitim dünya 0-18 (3120 kare), v6b tarifi.
CV (19 dünya): ort %94,5, tam %76,5 (v6b 17 dünyada %72,9), tasarım %97,5 (%94,7). Maden tam %46 -> %70,
Orman %57 -> %73, Kanyon tasarım %89. Güven: ton margin >= 1,45 -> %95 (kapsama %78), sis >= 0,72 (%86).
Test8: Mantar ormanı ve Tapınak avlusu, 160 kare, bir kez.
| | Ortalama | Tam | Tema | Gölgeleme | Tasarım | Sis | Ton |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6b (paket) | 93,4 | 71,3 | 97,5 | 97,5 | 80,6 | 98,8 | 92,5 |
| **v8** | **95,1** | **76,9** | 98,1 | 99,4 | 85,0 | 99,4 | 93,8 |
| Mantar ormanı (v8) | 92,3 | 61,3 | 100 | 98,8 | 71,3 | 100 | 91,2 |
| Tapınak avlusu (v8) | 98,0 | 92,5 | 96,3 | 100 | 98,8 | 98,8 | 96,3 |
Ölçüt: ort >= %90 ve tam >= %70 tuttu, tasarım >= %90 tutmadı (%85) -> REDDEDİLDİ. Mantar ormanında klasik 23/31
"yuvarlak"; 23 hatanın 17'si cel/mürekkep gölgelemede: iki tonlu ışık köşeli yüzleri aynı banda topluyor, köşelilik
kayboluyor. Yanlış tasarım kararlarının ortalama margin'i 0,76, doğruların 3,03. Test8'de (test sonrası bakıldı)
tasarım margin >= 1,5: %99,2 doğru, kapsama %75. CV ton eşiği 1,45 test8'de %98,5 doğru (kapsama %83).
Yayın kararı (test sonrası, açıkça): v8 paketteki v6b'den test8'de ve CV'de iyi -> paket v8'e geçer.

## Deney 12 (v9, yayınlanan): cel/mürekkepte köşe tonu — test9 KABUL
Kök neden (v8 test8 hatası): cel/mürekkepte ışık 2 banda kesiliyor, komşu köşeli yüzler aynı banda düşüyor.
Motor: klasik tasarımda bant içi ton korunur, lambert = mix(kesik, ham, 0,3) (onizleme_v9/kirpik.png ile seçildi).
776 klasik cel/mürekkep kare yeniden çizildi (piksellerin %30-44'ü değişti). Eğitim dünya 0-20 (3280 kare).
CV (21 dünya, aynı tarif):
| | Ortalama | Tam | Tasarım | Cel/mürekkep klasik tasarım (776) | Mantar ormanı tasarım | Mantar tam |
|---|---:|---:|---:|---:|---:|---:|
| v8 motor kareleri | 94,7 | 77,2 | 97,9 | 95,1 | 75,0 | 63,7 |
| **v9 kareleri** | **94,9** | **77,5** | **98,5** | **97,0** | **85,0** | **72,5** |
Kötüleşen: Liman tasarım 99,4 -> 95,6. Ön kayıt kuralı (v9 CV tam eşleşmede v8'den kötü değil) tuttu -> test9.
Test9: Buz mağarası ve Kayalık sahil, 160 kare, bir kez.
| | Ortalama | Tam | Tema | Gölgeleme | Tasarım | Sis | Ton |
|---|---:|---:|---:|---:|---:|---:|---:|
| v8 (paket) | 94,9 | 79,4 | 93,1 | 99,4 | 100 | 91,9 | 90,0 |
| **v9** | **94,9** | **79,4** | 93,8 | 99,4 | 100 | 91,9 | 89,4 |
| Buz mağarası (v9) | 92,5 | 71,3 | 91,2 | 98,8 | 100 | 86,3 | 86,3 |
| Kayalık sahil (v9) | 97,3 | 87,5 | 96,3 | 100 | 100 | 97,5 | 92,5 |
Ölçüt (ort >= %90, tam >= %70, tasarım >= %90) tuttu -> KABUL. Cel/mürekkep klasik kareler 29/29 doğru.
Dürüst not: paketteki v8 de aynı karelerde tasarımı %100 ve tamı %79,4 okuyor. Kazanç motordan (köşeler artık
görünür), okuyucudan değil; test iki okuyucuyu ayırmıyor. Yayın: v9 (motor + 21 dünyalı ağırlık), CV'de biraz iyi.
Buz mağarasında tema (%91) ve sis (%86) zayıf. Paket = kilitli tahmin 160/160 (disa_aktar6.py).
