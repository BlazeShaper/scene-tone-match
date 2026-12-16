# Ton kalibrasyonu · ön kayıt · 2026-12-16 (testten önce yazıldı)

Sorun (RAPOR.md): Oyunda bir ton adımı tone() değerini ~0,365 kaydırıyor, eşik tau = 0,55. recommend tek adımı kaçırıyor.

## Yöntem (motordan bağımsız, her oyuna uygulanabilir)
1. Oyundan K kare al (kalibrasyon pozları, testte kullanılmaz).
2. Her kareye eğitim motorunun grade çarpanını lineer uzayda uygula: g = -1, 0, +1 (R×(1+.36g), G×(1+.018g), B×(1−.35g)).
3. s = medyan |tone(g=±1) − tone(0)| (iki yön, tüm kareler).
4. tau_kal = 0,55 × s. (Eğitimde bir adım ≈ 1,0 tone birimi, tau 0,55; oran korunur.) Model koduna dokunulmaz: m.cfg["tone"]["tau"] = tau_kal.

Kalibrasyon pozları: sonuc.json sıralı poz listesinde indeks 0, 5, 10, ..., 50 (11 poz). Test: kalan 44 poz.

## Test (bir kez çalışır)
Ton oyunun içinde değiştirilir (kareye çarpan değil): kopyada çalışma anında tüm Light3D renkleri, ortam ışığı rengi, sis ışık rengi, hacimsel sis albedo/emisyon aynı çarpanla (lineer) kaydırılır; gece-gündüz denetleyicisinin işlemesi durdurulur (titreşim ve güneş rengi yazımı). Gökyüzü shader'ı ve ışıyan malzemeler (mum alevi, pencere) değişmez. Her test pozunda 3 seviye, 132 kare.

- T1 recommend, aynı poz, ref seviyesi ≠ kare seviyesi (6 durum × 44 = 264): beklenen adım = işaret(ref − kare).
- T2 correct(), aynı poz, ref seviye a, başlangıç b, tüm 9 çift × 44 = 396: son seviye = a mı; yanlış yöne adım sayısı.
- T3 (ikincil, ölçüt yok): farklı poz referansı, aynı grup (iç/dış), recommend doğruluğu; aynı seviyede "keep" oranı.

Her test tau = 0,55 (paket) ve tau_kal ile raporlanır.

## Kabul ölçütleri (tau_kal ile)
- T2 referans seviyesinde biten ≥ %90 ve yanlış yöne adım ≤ %1.
- T1 doğruluk ≥ %90.
Tutarsa: kalibrasyon skill'i yazılır. Tutmazsa: skill yazılmaz, neden raporlanır.
