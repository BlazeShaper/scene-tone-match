# Hibrit 12: tarz okuma ve tarz aktarma

Amaç: tek referans görselden beş sanat ayarını (renk teması 5, gölgeleme 3, obje tasarımı 3, sis 3, ton 3) okuyup
sahneyi motor içinde o tarzda yeniden çizmek.

Veri: eğitim dünyaları 0-7, pozlar 600-659, her kare rastgele tarz ve palet. Test: dünyalar 8-10 (hiç görülmedi),
pozlar 700-729, rastgele tarz. Seçim yalnız eğitimde dünya-dışarıda çapraz doğrulama ile.

Özellik: DINOv2-small katman 5, 9, 12 token ortalaması ve std'si + renk/ışık/kenar istatistikleri. Ayar başına ridge sınıflayıcı.

Kabul (test bir kez): beş ayarın ortalama doğruluğu >= %85 ve beş ayarın birden doğru olduğu kare oranı >= %50.
Rastgele tahmin ortalaması %29, tam eşleşme %0,2.

## Ek (test öncesi, test hiç çalışmadan)
Eğitim çapraz doğrulamasında ton %63 kaldı: noir temasında doygunluk 0 olduğu için ton görselde hiç görünmüyordu
(etiket gözlenemez). Düzeltme: doygunluğu düşük temalarda ton, renk silindikten sonra filtre olarak da uygulanır
(doğal tema değişmez). Sis için derinlik bandı renk özellikleri ve H11 ton tahmini özelliklere eklendi.
Tüm kareler yeniden üretildi (kareler2). Kabul ölçütü değişmedi.

## Ek 2: tam eşleşmeyi yükseltme (ilk test sonucundan sonra)
İlk test kullanıldı (ort %85,3, tam %45,6, reddedildi). Yeni deney:
- Eğitim: dünya 0-7, pozlar 600-779 (1440 kare; 600-659 eskiler, 660-779 yeni, tohum 22).
- Yeni test: dünya 8-10, pozlar 900-959, tohum 14, 180 kare. Bu dünyalar eğitimde hiç yok; ilk test aynı dünyalarda
  yapıldığı için bu test "yeni kamera ve yeni tarz" testi olarak raporlanır. Test sonuna kadar açılmaz, bir kez çalışır.
- Özellik: DINO katman ort/std + bölge (zemin/obje/yapı) bazlı DINO ortalamaları + renk/derinlik bandı/ton; aynalı kare ortalaması.
- Adaylar: ridge, temaya koşullu ridge, küçük MLP topluluğu. Seçim dünya-dışarıda CV tam eşleşmesine göre.
- Kabul: ortalama >= %85 ve tam eşleşme >= %50 (değişmedi). Hedef tam eşleşme >= %60.

## Ek 3: karanlık sahne ve dünya-şekil karışması (Deney 3)
Teşhis (test2 hataları): Maden'de klasik tasarımın 12/12'si "yuvarlak oyuncak" okundu (madenin kendi kayaları yuvarlak);
Liman'da yuvarlak oyuncak 7/13 "klasik"; Maden'de normal sis 10/22 "yoğun". Model dünyanın kendi şeklini tarz sanıyor.
Değişiklik: parlaklığı dengelenmiş görünümde DINO istatistikleri, kenar yön histogramı, iki ölçekli yapı tensörü
tutarlılığı (düz kenar / kavis), obje bölgesinde yumuşak gölge oranı. Eğitim verisi aynı (dünya 0-7, 1440 kare).
Yeni test (test3, tohum 15, bir kez): yeni dünyalar 11 Yeraltı mezarlığı ve 12 Sera (pozlar 1100-1159, 120 kare, hiç
görülmedi) + dünya 8-10 yeni pozlar 1000-1039 (120 kare). Eski model (v2) ve yeni model (v3) aynı karelerde ölçülür.
Kabul (v3): yeni dünyalarda ortalama >= %85 ve tam >= %50; ayrıca tüm test3'te tam eşleşme v2'den yüksek.
Seçim yalnız eğitim dünyalarında dünya-dışarıda CV ile.
## Ek 4: dünya çeşitliliği (v4), test öncesi yazıldı
Test3 kullanıldı (v3 kabul: yeni dünyalarda ort %91,7, tam %69,2; tüm test tam %63,3 > v2 %61,3). Kazanç küçük ve
Maden'de tam eşleşme %25 kaldı (sis %55, tasarım %68): model dünyanın kendi şeklini tarz sanıyor.
Varsayım: eğitimde daha çok dünya bu karışmayı azaltır.
- Eğitim: dünya 0-7 eski 1440 kare + dünya 8-12 yeni pozlar 1200-1319 (600 kare, tohum 23). Test3 kareleri eğitimde yok.
- Yeni test: hiç kullanılmamış iki yeni dünya, 13 Çöl harabesi (yuvarlak kubbe ve sütunlar, açık alan) ve
  14 Kanalizasyon (kapalı tünel, borular, kısa derinlik). Pozlar 1400-1479, tohum 16, 160 kare.
- Özellikler v3 ile aynı. Seçim: 13 dünyada dünya-dışarıda CV (λ 1000/3000, w 3/6).
- Kabul (test bir kez): v4 (0-12 eğitimli) yeni dünyalarda tam eşleşme > v3 (0-7 eğitimli) aynı karelerde tam eşleşme
  ve v4 ortalama >= %88.
## Ek 5: farklı dünyadan referansla ton düzeltme (test öncesi yazıldı)
Eski durum (H11, paket): farklı dünya referansında %76,7, aynı dünyada %98,2. Sorun: bilinmeyen dünyanın malzeme
rengi ile ton tek kareden ayrılamıyor. Gözlem: tarz okuyucu, görmediği dünyalarda tonu tek kareden ~%90 okuyor
(farklı temalar ve rastgele paletlerle eğitildiği için).
Yöntem (ayar yok, CV gerekmez): referansın ton seviyesi Lr = okuyucu; mevcut seviye Lg = okuyucu. Eşitse dur.
Değilse Lr yönünde bir adım at, yeni kareyi oku; Lr'ye yaklaşmadıysa her şeyi geri al. En fazla 2 adım.
Okuyucu: v3 (yalnız dünya 0-7 ile eğitildi; cv4 seçimi).
Test: hiç ton testi görmemiş dünya 13 ve 14, pozlar 1500-1509, 2 palet, 3 ton (doğal ayarlar), 120 kare, tohum 2028.
Vaka kurgusu H11 ile aynı: her dünya 10 poz x 3 başlangıç x 3 hedef; aynı dünya 180 vaka, farklı dünya 180 vaka.
Kontrol: paketteki H11 ton modeli (correct) aynı vakalarda.
Kabul: farklı dünyada okuyucu yöntemi doğruluğu > kontrol ve yanlış yön adımı <= kontrol. Aynı dünya da raporlanır.
## Ek 6: ton zayıflığı ve daha çok dünya (v5), test öncesi yazıldı (2026-12-15)
Test4 kullanıldı: v4 kabul (yeni dünyalarda ort %94,5, tam %75,6; v3 %92,8 / %67,5). En zayıf ayar ton (%86,3).
Teşhis: ton hatalarının 11/22'si gün batımı temasında (11/29 kare). Bu temada mult=(1.18,.78,.56): sıcak tonda
kırmızı 1'de kırpılıyor, mavi sıfıra yaklaşıyor; ton bilgisi rastgele paletle karışıyor. Palete bağlı olmayan tek
ipucu sisteki atmosfer rengi; kısa derinlikli Kanalizasyon'da ton %83,8.
Değişiklikler:
- Yeni özellik (renk oranı): kırpılmamış piksellerde (tüm kanallar 0,03-0,97) log(R/G), log(B/G) 8x8 histogramı,
  tüm kare ve en uzak derinlik bandı (üst %40 uzaklık) için ayrı; ayrıca kanal başına kırpılmış/sıfıra yakın oran.
- Veri: v4 eğitimi (dünya 0-12) + test4 kareleri (dünya 13-14, 160) + tüm 15 dünyada yeni pozlar 1600-1639
  (600 kare, tohum 24).
- Yeni test: hiç kullanılmamış iki yeni dünya, 15 Fabrika (kapalı uzun hol, kolon, tank, bant) ve 16 Bataklık
  (açık su, iskele, kazıklı kulübe, çıplak ağaç). Pozlar 1700-1779, tohum 17, 160 kare. Önizleme yalnız doğal
  ayarla pozlar 5000-5003'te yapıldı (test pozları değil).
- Seçim: 15 dünyada dünya-dışarıda CV. Adaylar: v4 özellikleri (λ3000 w3) ve renk oranlı (λ 1000/3000, w 3).
- Kabul (test bir kez): v5 yeni dünyalarda tam eşleşme > v4 (0-12 eğitimli, paketteki) aynı karelerde ve
  v5 ortalama >= %90. Ton doğruluğu ayrıca raporlanır.
