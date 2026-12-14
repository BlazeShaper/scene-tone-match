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
