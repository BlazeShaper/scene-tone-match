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
