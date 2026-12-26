# Inksum

**Bir işlemi elinle yaz. Sıfırdan yazılmış bir sinir ağı okusun, çözsün ve el yazını öğrensin.**

[English](README.md) · [Tarayıcıda dene](https://ebensu.github.io/inksum/) · [Matematiği](docs/MATH.tr.md)

![Elle 12×(3+4) yazılıyor, ağ her işareti kırmızıyla okuyup 84 sonucunu veriyor](assets/demo.gif)

Eğitim kodunda PyTorch ya da TensorFlow, sayfanın arkasında sunucu yok. Katmanlar, geri yayılım ve Adam NumPy ile yazıldı. Sayfa aynı ağı hem ileri hem geri yönde, yaklaşık 320 satır düz JavaScript ile çalıştırır.

## Ne yapar?

- Çizimdeki işaretleri ayırır ve `0–9 + − × ÷ ( )` işaretlerini okur.
- Kararsız kaldığı yerde işlem kurallarına başvurur: Viterbi araması, geçerli okumalar içinden en olası olanı seçer.
- Kesirlerle tam hesap yapar; `1÷3+1÷6` tam olarak `1/2` eder.
- Kararını gösterir: hangi piksellerin desteklediğini ve gizli katmanların nasıl tepki verdiğini.
- Düzeltmelerden tarayıcıda öğrenir. Yazılanlar cihazdan çıkmaz; sayfanın güvenlik politikası (CSP) başka sunucuya istek gönderilmesini engeller.

## Sonuçlar

Bütün sayılar ağın eğitimde görmediği verilerden gelir. İkinci tablo, sayfadaki JavaScript kodu ve 8 bitlik ağırlıklarla ölçüldü.

| Tek işaret | Doğruluk |
|---|---|
| MNIST test kümesi, 10.000 rakam | %98,70 |
| Üretilmiş işaretler, 7.000 (eğitimle aynı üreteçten, yani kolay bir test) | %99,99 |

| 2.000 işlem, bütün işaretler doğru olmalı | Doğru okunan |
|---|---|
| Veri çoğaltma yok, işlem kuralı yok | %85,0 |
| Veri çoğaltma yok, işlem kuralı var | %87,4 |
| Veri çoğaltma var, işlem kuralı yok | %92,2 |
| **İkisi de var** | **%93,2** |

İşlemler MNIST test rakamları ve yeni üretilmiş işaretlerle kuruldu. Son modelde işlem kuralları 21 yanlış okumayı düzeltti, hiçbir doğru okumayı bozmadı. Kalan hataların önemli bir bölümü ağdan önce oluşuyor: işlemlerin %2,5'inde işaretler doğru ayrılamadı. En sık karışan çift, eğik `1` ile `(`.

**El yazısını gerçekten öğreniyor mu?** Alışılmadık derecede eğik yazan altı yapay yazar, ilk *k* hatayı düzeltti. Hata oranı aynı yazarın *diğer* rakamlarında ölçüldü:

| Düzeltme | Bu yazardaki hata | Standart rakamlarda doğruluk |
|---|---|---|
| 0 | %13,9 | %99,34 |
| 1 | %14,4 | %99,32 |
| 3 | %15,0 | %99,14 |
| 5 | %14,1 | %99,14 |
| 10 | %11,9 | %99,03 |
| 20 | %10,0 | %99,06 |

Yani ilk düzeltmeler yalnızca o şekli öğretir, başka yerde küçük bir kayba bile yol açabilir. Genel kazanç on düzeltme civarında başlar ve standart rakamlarda küçük bir kayıpla gelir. (Buradaki standart rakamlar, MNIST test kümesinin ikinci yarısıdır.)

## Nasıl doğrulandı?

- Geri yayılım, hem ağırlıklar hem girdi için merkezi farklarla 10⁻⁷'nin altında bağıl hatayla uyuşur.
- 50 Adam adımından sonra ağırlıklar PyTorch ile 10⁻⁹ içinde aynıdır.
- Python ve JavaScript aynı çizimden aynı 28×28 görüntüyü üretir.
- JavaScript gradyanı da sayısal türevle karşılaştırılır.

## Çalıştırma

```bash
python -m http.server -d docs   # uygulama: http://localhost:8000

pip install -r requirements-dev.txt
python -m pytest                # 28 test
python scripts/train.py         # MNIST'i indirir; 2 çekirdekte 6 dakika
python scripts/export_web.py    # docs/model.js dosyasını yazar
python scripts/make_eval.py && node scripts/evaluate.js   # tabloları yeniden üretir
```

Ağ 784 → 384 → 128 → 16 yapısında, ReLU ve dropout kullanır: 352.784 parametre.

## Sınırlar

Tek satır okur, birbirine değen işaretleri ayıramaz; kesir çizgisi, üs ve ondalık virgül bilmez. İşlem işaretleri gerçek kişilerin yazısından değil, üretilmiş çizimlerden öğrenildi. Testteki işlemler de tek seferde yazılmadı, parçalardan kuruldu. Gerçek başarı kişinin yazısına göre değişir.

## Veri ve lisans

Rakamlar: [MNIST](https://yann.lecun.com/exdb/mnist/) (Yann LeCun, Corinna Cortes, Christopher J.C. Burges). Kod MIT lisanslıdır; `docs/model.js` içindeki rakam görüntüleri bu lisansa girmez, ayrıntı [DATA_LICENSE](DATA_LICENSE) dosyasındadır. Andika ve Playpen Sans yazı tipleri (OFL) `docs/fonts` içindedir.
