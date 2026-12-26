# Matematiği

[English](MATH.md)

Bir yığın (batch), her satırı bir örnek olan matristir. $G$ her yerde "kaybın bu katmanın çıktısına göre türevi" demektir ve bir üst katmandan gelir.

## 1. İleri yön

$$Z^{(l)} = A^{(l-1)}W^{(l)} + \mathbf{1}\,b^{(l)}, \qquad A^{(l)} = \max(0, Z^{(l)}), \qquad P = \mathrm{softmax}(Z^{(L)})$$

Kayıp, $\varepsilon = 0{,}02$ etiket yumuşatmalı çapraz entropidir:

$$L = -\frac1n\sum_{i=1}^{n}\sum_{k=1}^{K} T_{ik}\log P_{ik}, \qquad T_{ik} = (1-\varepsilon)\,[k=y_i] + \frac{\varepsilon}{K}$$

## 2. Softmax ve çapraz entropi

Softmax tek başına dolu bir Jacobi matrisi verir. Logaritmayla birlikte alınınca hemen her şey sadeleşir:

$$\log P_{ik} = Z_{ik} - \log\sum_j e^{Z_{ij}} \quad\Longrightarrow\quad \frac{\partial \log P_{ik}}{\partial Z_{im}} = [k=m] - P_{im}$$

$$\frac{\partial L}{\partial Z_{im}} = -\frac1n\sum_k T_{ik}\big([k=m] - P_{im}\big) = \frac1n\Big(P_{im}\underbrace{\sum_k T_{ik}}_{=1} - T_{im}\Big) = \frac{P_{im}-T_{im}}{n}$$

Tahmin eksi hedef: geri yönü başlatan `G` budur (`inksum/loss.py`).

## 3. Tam bağlı katman

$Y = XW + \mathbf 1 b$ için $W_{ab}$ yalnızca $Y$'nin $b$ sütununu etkiler ve $\partial Y_{ib}/\partial W_{ab} = X_{ia}$ olur. Buradan

$$\frac{\partial L}{\partial W_{ab}} = \sum_{i,j} G_{ij}\frac{\partial Y_{ij}}{\partial W_{ab}} = \sum_i G_{ib}X_{ia} = (X^{\top}G)_{ab}$$

$$\frac{\partial L}{\partial b} = \mathbf 1^{\top}G, \qquad \frac{\partial L}{\partial X} = G\,W^{\top}$$

Boyutlar iyi bir sağlamadır: $X^\top G$ çarpımı $(n_{in}\times n)(n\times n_{out})$ boyutludur, yani $W$ ile aynıdır. `inksum/layers.py` içinde bunlar üç satırdır.

## 4. ReLU ve dropout

$$\frac{\partial L}{\partial X} = G \odot [X>0]$$

ReLU'nun 0 noktasında türevi yoktur; kod orada 0 kullanır. Dropout rastgele bir maskeyle çarpar ve tutma olasılığına böler. Böylece beklenen değer değişmez, test sırasında ölçekleme gerekmez:

$$\mathbb E\left[\frac{m}{1-p}\,x\right] = \frac{(1-p)\,x}{1-p} = x, \qquad m\sim\mathrm{Bernoulli}(1-p)$$

## 5. Başlangıç ağırlıkları

ReLU'dan beslenen ve ağırlıkları sıfıra göre simetrik olan bir katman için:

$$\mathrm{Var}(z) = n_{in}\,\mathrm{Var}(w)\,\mathbb E[a^2], \quad \mathbb E[a^2]=\tfrac12\mathrm{Var}(z_{prev}) \;\Longrightarrow\; \mathrm{Var}(w)=\frac{2}{n_{in}}$$

Bu varyansla sinyal katmandan katmana ne söner ne patlar (He ve ark., 2015).

## 6. Türev doğru mu?

$$\frac{f(\theta+h)-f(\theta-h)}{2h} = f'(\theta) + \frac{h^2}{6}f'''(\theta) + O(h^4)$$

Merkezi farkın hatası $h^2$, tek yönlü farkın hatası $h$ mertebesindedir. Testler 64 bitlik aritmetikte $h = 10^{-6}$ kullanır; burada kesme ve yuvarlama hatalarının ikisi de çok küçüktür. Her ağırlık, sapma ve girdi için bağıl hatanın $10^{-7}$ altında kalması istenir.

## 7. Adam

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad \theta_t=\theta_{t-1}-\eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}$$

$1-\beta^t$ ile bölmenin nedeni, $m_0 = 0$ başlangıcının ilk ortalamaları sıfıra çekmesidir. Ortalaması sabit bir gradyan için:

$$\mathbb E[m_t] = (1-\beta_1)\sum_{s=1}^{t}\beta_1^{t-s}\,\mathbb E[g] = (1-\beta_1^t)\,\mathbb E[g]$$

## 8. Hangi pikseller bu cevabı savundu?

Geri yayılım ağırlıklarda durmak zorunda değildir. Girdiye kadar sürdürülünce sayfadaki mavi ve kırmızı pikseller çıkar:

$$e = x \odot \nabla_x\Big(z_c - \frac1K\sum_k z_k\Big)$$

Bu birinci mertebeden bir açıklamadır: puanın bu çizimin yakınında nasıl değiştiğini söyler, insan anlamında bir gerekçe vermez.

## 9. Geçerli bir işlem okumak

$P_t(c)$, $t$ konumunda $c$ işaretinin olasılığı olsun. $s$ durumu, önceki işaretin türünü (başlangıç, işlem, rakam, kapanan parantez) ve açık parantez sayısını tutar; $\delta$ ise dilbilgisinin geçiş fonksiyonudur. En iyi geçerli okuma şu bağıntıyla bulunur:

$$V_t(s') = \max_{s,\,c\,:\,\delta(s,c)=s'} \big[V_{t-1}(s) + \log P_t(c)\big]$$

Okuma bir rakam ya da kapanan parantezle, açık parantez kalmadan bitmelidir. Bütün okumaları denemek $16^n$ adım sürerdi; bu yöntem $n$ ile durum sayısının çarpımıyla orantılıdır. Olasılığı 0,004 altındaki işaretler hesaba katılmaz. Böylece kurallar bir kararsızlığı çözebilir ama ağın dışladığı bir işareti uyduramaz.
