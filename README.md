# Energy Forecast AI Agent Architecture

Bu yapı, tahminleri önceden CSV dosyasına yazıp oradan okumaz.
Model eğitilir, `.pkl` dosyası olarak kaydedilir ve kullanıcı her tarih sorduğunda model anlık tahmin üretir.

## Dosya Yapısı

```text
energy_data.csv
   ↓
train_and_save(...)
   ↓
models/trained_energy_consumption_model.pkl
models/trained_renewable_share_model.pkl
   ↓
EnergyForecastAgent.predict_daily("2027-03-12")
   ↓
Tarih bazlı canlı tahmin cevabı
```

## Eğitim

```bash
python energy_agent_model.py --csv energy_data.csv --model-dir models --train
```

## Tek gün tahmini

```bash
python energy_agent_model.py --csv energy_data.csv --model-dir models --predict-date 2027-03-12
```

## Python içinde kullanım

```python
from energy_agent_model import EnergyForecastAgent

agent = EnergyForecastAgent("models")
result = agent.predict_daily("2027-03-12")
print(result)
```

## Dönen bilgiler

- Tahmini toplam enerji tüketimi
- Tahmini yenilenebilir enerji oranı
- Yenilenebilir enerjiyle karşılanabilecek tahmini miktar
- Yenilenebilir olmayan enerji ihtiyacı
- Enerji tüketimi için %95 tahmin aralığı
- Yenilenebilir oran için %95 tahmin aralığı
- Model hata metrikleri

## Not

Eğitim CSV'si yalnızca modeli eğitmek için kullanılır. Kullanıcı sorgularında sonuç CSV'den okunmaz; kaydedilmiş model dosyaları yüklenir ve istenen tarih için tahmin hesaplanır.

Çalıştırmak için:
<img width="753" height="806" alt="image" src="https://github.com/user-attachments/assets/9af42730-47ef-42ba-9ccf-387874e6da45" />
