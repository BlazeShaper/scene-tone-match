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
## Ek 7: yuvarlak tasarım büyük yapılarda da görünsün (v6), test öncesi yazıldı (2026-12-15)
Test5 kullanıldı (v5 kabul, küçük kazanç). Fabrika'da yuvarlak oyuncak 22/26 "klasik" okundu: motor yalnız 6 m'den
küçük kutuları küreye çeviriyordu, uzun kolon/kiriş/bantlar değişmiyordu (etiket gözlenemiyordu).
Motor değişikliği: yuvarlak oyuncak tasarımında en uzun kenarı >= 6 m ve orta kenarı < 1,5 m olan kutular
(kolon, kiriş, bant, kemer) kapsüle döner. Klasik ve çarpık tasarım kareleri birebir aynı kalır; yalnız yuvarlak
tasarımlı eğitim kareleri yeniden çizilir ve özellikleri yeniden çıkarılır.
- Eğitim: dünya 0-14, v5 ile aynı 2800 kare (yuvarlak olanlar yeni tanımla).
- Özellik: v5 (renk oranı dahil). Seçim 15 dünyada CV: renk oranlı ve renk oransız, λ3000 w3.
- Test6: dünya 15 Fabrika ve 16 Bataklık, yeni pozlar 1800-1879, tohum 18, 160 kare. Bu iki dünya eğitimde ve
  seçimde hiç yok; test5'te bir kez (eski tanımla) kullanıldı, bu yüzden "yeni kamera, yeni tarz, yeni tasarım
  tanımı" testi olarak raporlanır.
- Kabul (bir kez): ortalama >= %90, beşi birden >= %70 ve Fabrika'da tasarım doğruluğu >= %90.
  Paketteki v4 aynı karelerde bilgi için ölçülür (eski tanımla eğitildiği için ölçüt değil).
## Ek 8: eksik analizi ve yol haritası (2026-12-15, v6 testi beklenirken)
Kaynak: 15 dünyalı CV, v5 renk oranlı aday (cv6_tahmin.npz), 2800 kare. 808 karede en az bir hata var; 702'sinde
tek hata. Tek hatanın ayarı: sis 288, ton 245, tasarım 127, tema 21, gölgeleme 21. Yani tam eşleşmeyi en çok sis
ve ton kaybettiriyor.
1. Sis (en büyük kayıp). Açık-normal karışması 105+101 kare. Zayıf dünyalar kapalı ve kısa derinlikli olanlar:
   Kütüphane %69,5, Uzay istasyonu %73,2, Yeraltı mezarlığı %78,8, Maden %81,2; tema olarak noir %72,4 (sis rengi gri,
   sahne de gri). Mevcut özellikler sisi çoğunlukla renkten okuyor; sisin asıl izi uzaklıkla kontrastın ve renk
   çeşitliliğinin azalması. -> v7: derinlik bandına göre yerel kontrast, karo renk dağılımı, doygunluk ve kenar
   gücü, uzak/yakın oranları (pozlama dengelenmiş kopyada da).
2. Ton. Açık siste ton %82,3, yoğun siste %95,7: sis yoksa paletten bağımsız tek ipucu (atmosfer rengi) kayboluyor.
   Palet ve ton ikisi de kanal başına çarpan; tek kareden kısmen ayrıştırılamaz (veri tasarımının sınırı).
   Gün batımı %77. -> Eğitimle büyük kazanç beklenmiyor; README'de sınır olarak yazılır. Güven (margin) kalibrasyonu
   ile "emin değilim" bilgisi verilir.
3. Tasarım. Klasik -> yuvarlak 120 kare: Orman %70,9, Maden %63,7 (dünyanın kendi doğal yuvarlak şekilleri).
   v6 kapsül değişikliği kısmen yardım edebilir; v6 CV'sinde ölçülecek.
4. Güven. Kullanıcıya her ayar için margin veriliyor ama ne anlama geldiği ölçülmedi. -> CV dışı tahminlerle
   margin'e göre doğruluk tablosu; README'de "margin < x ise bu ayara güvenme" kuralı.
5. Model dışı, bu turda yapılmayacak: farklı dünya referansıyla ton (%43, tek kareden ayrıştırılamaz), gerçek oyun
   görüntüsünde doğrulama (veri yok), madende yüzey sınıfı etiket tutarsızlığı.
Sıra: v6 bitir ve yayınla -> v7 sis özellikleri (aşağıda) -> güven kalibrasyonu -> README güncelle.

## Ek 9: v7 sis özellikleri, test öncesi yazıldı
- Eğitim: v6 verisi (dünya 0-14) + test6 kareleri (Fabrika, Bataklık; test6 kullanıldıktan sonra) = 17 dünya.
- Özellik: v6 seçimi + sis bloğu (katman derinlik bandı başına: karo içi parlaklık std ortalaması, karo ortalamaları
  std, doygunluk, kenar gücü, banda ait ortalama renge uzaklık; ham ve pozlama dengelenmiş; uzak/yakın ve orta/yakın
  log oranları).
- Seçim: 17 dünyada dünya-dışarıda CV, sis bloklu ve bloksuz (λ3000 w3).
- Test7: iki yeni dünya, 17 Arşiv deposu (kapalı, kısa derinlik, raflar: sis zor) ve 18 Kanyon (açık, doğal yuvarlak
  kayalar: tasarım zor). Pozlar 1900-1979, tohum 19, 160 kare. Önizleme yalnız doğal ayarla pozlar 5000-5003.
- Kabul (bir kez): v7 tam eşleşme > v6 (aynı kareler) ve v7 sis doğruluğu > v6 sis doğruluğu, ortalama >= %90.
### Ek 9 düzeltmesi (test7 kareleri hiç çizilmeden, 2026-12-15)
Keşif (yalnız eğitim dünyaları 0-7, seçim değil): sis bloğu sis doğruluğunu artırmadı (%83,4 -> %83,1), Kütüphane'de
düşürdü (%78,9 -> %66,7). Aynı pozun üç sis seviyesiyle çizimi (onizleme_v7/sis_eski_yeni.png): kapalı kısa
mekânlarda açık ve normal sis neredeyse aynı görünüyor; normal sis fog_k=0,022 ile 10 m'de yalnız %14 karışıyor.
Etiket gözlenemiyor (kapsül sorununun benzeri). Motor değişikliği: normal sis fog_k 0,022 -> 0,045 (10 m'de %27,
20 m'de %53); açık (0) ve yoğun (0,11) değişmez. Tüm normal sisli kareler yeniden çizilir, özellikleri yeniden çıkar.
v7 = v6 + yeni sis tanımı; sis bloğu yalnız CV'de kazanç verirse eklenir (adaylar: bloklu/bloksuz).
Test7, kabul ölçütü ve dünyalar değişmedi; v6 ile karşılaştırma aynı test7 karelerinde yapılır (v6 eski sis
tanımıyla eğitildiği için v6'nın sis doğruluğu bilgi amaçlı; kabul: v7 tam > v6 tam, v7 sis > v6 sis, ort >= %90).
Bilinen sınır: noir temasında karanlık dünyalarda sis her tanımla zor görünür (gri sis, siyah sahne).
## Ek 10: v7 CV'de reddedildi; yayınlanacak model ve son test (test7 hiç çalışmadan yazıldı)
v7 (normal sis 0,045) 17 dünyalı CV: sis %85,5 (v6 tanımıyla 15 dünyada %87,6), tam %71,4. Dünya 0-14'te sis
karışması: açık<->normal 206 -> 103, normal<->yoğun 144 -> 318. Kısa mekânlarda görünen sis miktarı sahne
derinliğine bağlı; üç seviye tek kareden her derinlikte ayrışmıyor, eşiği kaydırmak sorunu taşıyor. v7 test
edilmedi, test7 harcanmadı. Sis tanımı 0,022'ye geri döner (kapsül ve dünya 17-18 kalır). Sis bloğu eklenmez.
Yayınlanacak model (v6b): v6 tarifi (renk oranlı, λ3000 w3, kapsül, sis 0,022) dünya 0-16 ile eğitilir (v6 eğitimi +
test6 kareleri). Güven tablosu: aynı tarifle 17 dünyada CV dışı margin.
Test7 (bir kez): 17 Arşiv deposu, 18 Kanyon, pozlar 1900-1979, tohum 19, 160 kare; normal sisli kareler 0,022 ile
yeniden çizilir. v6 (0-14) ve v6b (0-16) aynı karelerde. Kabul (v6b): ortalama >= %90 ve tam >= %70.
## Ek 11: v8, tasarım her dünyada görünsün (test öncesi, 2026-12-15)
Test7 kullanıldı (v6b ret: Kanyon'da klasik 31/32 "yuvarlak"). Kök neden: klasik tasarımda küreler 12x6 parçalı
ama yumuşak gölgelendiriliyor; yuvarlak tasarımdaki kürelerden ayırt edilmiyor. Doğal dünyalar (Kanyon, Maden,
Orman) çoğunlukla kürelerden oluşuyor.
Motor: klasik tasarım düz yüzlü (köşeli, low-poly) gölgelendirilir (ekran türevinden yüz normali). Kutular zaten
düz yüzlü, değişmez; küreler ve silindirler köşeli görünür. Çarpık ve yuvarlak tasarım değişmez. Yalnız klasik
tasarımlı kareler yeniden çizilir (onizleme_v8/design_faceted.png).
- Eğitim: dünya 0-18 = v6b eğitimi (0-16) + test7 kareleri (17-18), 3120 kare, v6b tarifi (renk oranlı, λ3000 w3).
- Test8: iki yeni dünya, 19 Mantar ormanı (organik: dev mantar şapkaları, yuvarlak taşlar) ve 20 Tapınak avlusu
  (taş sütunlar, heykel küreleri, basamaklar). Pozlar 2000-2079, tohum 20, 160 kare. Önizleme pozları 5000-5003.
- Kabul (bir kez): ortalama >= %90, beşi birden >= %70 ve tasarım >= %90. Paketteki v6b aynı karelerde bilgi için.
- 19 dünyalı CV ile güven tablosu yenilenir.

## Ek 12: v9, klasik tasarım cel/mürekkep gölgede de görünsün (test öncesi, 2026-12-15)
Test8 kullanıldı (v8 ret: tasarım %85 < %90). Kök neden: cel ve mürekkep gölgede ışık 2 banda kesiliyor; komşu köşeli
yüzler aynı banda düşünce tek renk oluyor, köşelilik yalnız bant sınırında basamak olarak kalıyor. Mantar ormanında
klasik 23/31 "yuvarlak", 17'si cel/mürekkep.
Motor: cel/mürekkepte klasik tasarımda her yüzün bant içi tonu korunur: lambert = mix(kesik, ham, facet), facet = 0,3.
Değer yalnız önizlemeyle seçildi (onizleme_v9/kirpik.png; 0 ve 0,5 ile karşılaştırma, test verisi yok). Yumuşak
gölge, çarpık ve yuvarlak tasarım değişmez. Yeniden çizilen: tasarım=0 ve gölge!=0 olan tüm eğitim kareleri.
- Eğitim: dünya 0-20 = v8 eğitimi (0-18) + test8 kareleri (19-20), v8 tarifi (renk oranlı, λ3000 w3, tema koşullu).
- Seçim (CV, 21 dünya, dünya dışarıda): v9 kareleri ile v8 motorunun kareleri aynı tarifle karşılaştırılır. Bilgi
  için cel/mürekkep klasik alt kümesinin tasarım doğruluğu. v9, CV tam eşleşmede v8 karelerinden kötüyse test
  harcanmaz, motor değişikliği geri alınır.
- Test9: iki yeni dünya, 21 Buz mağarası (buz kayaları, sarkıtlar, kristaller, sandıklar) ve 22 Kayalık sahil
  (kayalar, deniz, ahşap kulübe, iskele, fener). Pozlar 2100-2179, tohum 21, 160 kare. Önizleme pozları 9000-9003.
- Kabul (bir kez): ortalama >= %90, beşi birden >= %70 ve tasarım >= %90. Paketteki v8 aynı karelerde bilgi için.
- Raporlanacak: cel/mürekkep klasik karelerde tasarım doğruluğu; CV'den tasarım margin eşiği (%95).
