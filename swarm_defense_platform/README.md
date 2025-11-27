# Swarm Defense Platform

**Akademik Swarm İHA Savunma Deney Platformu**

Multi-swarm battle simülasyonu ve algoritma karşılaştırma platformu. Tamamen savunma odaklı, akademik araştırma ve algoritma performans analizi için geliştirilmiştir.

---

## 📋 Genel Bakış

Bu platform, farklı swarm (sürü) kontrol algoritmalarının performansını karşılaştırmak için tasarlanmış kapsamlı bir simülasyon ortamıdır.

### Senaryo

**3 Swarm Sistemi:**
- 🔵 **Mavi Swarm** (4 İHA): Bir kara hedefini savunur (defensive)
- 🔴 **Kırmızı Swarm** (4 İHA): Mavi'nin koruduğu hedefe saldırır (offensive + Mavi ile çatışır)
- ⚫ **Gri Swarm** (4 İHA): Başka bir kara hedefine saldırır (offensive)

**2 Kara Hedefi:**
- **Primary Base**: Mavi tarafından korunan
- **Secondary Outpost**: Gri tarafından hedeflenen

---

## 🎯 Özellikler

### 1. **Gerçekçi Fizik Simülasyonu**
- 3D quadcopter dinamikleri
- Hız ve ivme limitleri
- Çarpışma tespiti
- Sağlık/hasar sistemi

### 2. **4 Farklı Swarm Algoritması**

#### a) **Boids (Reynolds Flocking)**
- Separation, Alignment, Cohesion
- Tehdit kaçınma
- Hedef takibi

#### b) **Potential Field**
- Yapay potansiyel alanlar
- Çekici/itici kuvvetler
- Formasyon kontrolü

#### c) **Formation Control (Consensus-Based)**
- Konsensüs tabanlı koordinasyon
- Dinamik formasyon değişimi
- Grafik Laplacian tabanlı kontrol

#### d) **Simple RL (Heuristic)**
- Basit Q-learning benzeri karar mekanizması
- Durum değerlendirmesi
- Hedef önceliklendirme

### 3. **Kapsamlı Metrikler**
- **Mission Success**: Görev başarı oranı
- **Combat Effectiveness**: Savaş etkinliği
- **Efficiency**: Enerji ve kaynak verimliliği
- **Robustness**: Dayanıklılık ve adaptasyon
- **Formation Quality**: Formasyon kalitesi

### 4. **Görselleştirme**
- 2D top-down görünüm
- 3D perspektif
- Zaman serisi grafikleri
- Algoritma karşılaştırma grafikleri

---

## 🚀 Kurulum

### Gereksinimler
- Python 3.8+
- NumPy
- Matplotlib

### Kurulum Adımları

```bash
# Repository'yi klonlayın
cd swarm_defense_platform

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

---

## 💻 Kullanım

### Temel Kullanım

```bash
# Tek bir simülasyon çalıştırma
python main.py --blue formation --red boids --grey boids

# Farklı algoritma kombinasyonları
python main.py --blue boids --red potential_field --grey simple_rl

# Görselleştirme olmadan
python main.py --blue formation --red boids --grey boids --no-visualize

# Farklı random seed ile
python main.py --blue formation --red boids --grey boids --seed 123
```

### Algoritma Karşılaştırma Modu

Tüm algoritmaları sistematik olarak test edin:

```bash
# Tüm algoritmaları karşılaştır (5'er run)
python main.py --compare

# Daha fazla run ile
python main.py --compare --num-runs 10

# Sonuçları farklı dizine kaydet
python main.py --compare --num-runs 10 --output results/experiment1
```

---

## 📊 Çıktılar

Simülasyon çalıştırıldığında `results/` dizininde şu dosyalar oluşturulur:

```
results/
├── report_TIMESTAMP.txt              # Detaylı metin raporu
├── results_TIMESTAMP.json            # JSON formatında sonuçlar
├── snapshot_2d_TIMESTAMP.png         # 2D görünüm
├── snapshot_3d_TIMESTAMP.png         # 3D görünüm
├── history_TIMESTAMP.png             # Zaman serisi grafikleri
└── metrics_TIMESTAMP.png             # Metrik karşılaştırmaları
```

### Örnek Rapor

```
===============================================================================
SWARM ALGORITHM PERFORMANCE EVALUATION REPORT
===============================================================================

Algorithm: formation (Team: blue)
--------------------------------------------------------------------------------
Overall Score: 0.825

Metric Breakdown:
  Mission Success:      0.900
  Combat Effectiveness: 0.850
  Efficiency:           0.750
  Robustness:           0.820
  Formation Quality:    0.880
```

---

## 🔬 Algoritma Detayları

### 1. Boids Algorithm

**Kural Tabanlı Sürü Davranışı**

```python
# Temel parametreler
params = {
    'separation_radius': 5.0,
    'alignment_radius': 10.0,
    'cohesion_radius': 15.0,
    'separation_weight': 2.0,
    'alignment_weight': 1.0,
    'cohesion_weight': 1.0,
    'objective_weight': 1.5,
    'threat_avoidance_weight': 2.5
}
```

**Avantajlar:**
- Basit ve hızlı
- Düşük hesaplama yükü
- İyi yorumlanabilirlik
- Doğal görünen davranışlar

**Dezavantajlar:**
- Parametrelere hassas
- Karmaşık senaryolarda sınırlı
- Optimale yakın değil

### 2. Potential Field Algorithm

**Yapay Potansiyel Alan Yöntemi**

```python
# Potansiyel alan modeli
V_attractive = 0.5 * k_att * distance²
V_repulsive = 0.5 * k_rep * (1/distance - 1/radius)²

F = -∇V  # Kuvvet = potansiyelin gradyenti
```

**Avantajlar:**
- Gerçek zamanlı çalışır
- Sürekli kontrol
- İyi engel kaçınma

**Dezavantajlar:**
- Lokal minimumlar
- Osilayon riski
- Parametre ayarı zor

### 3. Formation Control

**Konsensüs Tabanlı Formasyon Kontrolü**

```python
# Konsensüs kontrolü
u_i = k_p * (desired_pos - current_pos) +
      k_v * Σ(neighbor_vel - current_vel)
```

**Avantajlar:**
- Güçlü formasyon
- Teorik garantiler
- İyi koordinasyon

**Dezavantajlar:**
- Yüksek hesaplama
- İletişim gereksinimi
- Reaktif değil

### 4. Simple RL

**Basitleştirilmiş Reinforcement Learning**

```python
# Değer tahmini
V(s,a) = w_objective * R_objective +
         w_survival * R_survival +
         w_threat * R_threat
```

**Avantajlar:**
- Adaptif davranış
- Multi-objective optimizasyon
- Öğrenme kapasitesi

**Dezavantajlar:**
- Hesaplama yoğun
- Tahmin belirsizliği
- Eğitim gerekebilir

---

## 📈 Performans Metrikleri

### Mission Success Score

**Savunma Görevi:**
```
score = base_survival * health_factor - breach_penalty

where:
  base_survival = 1.0 if survived, 0.0 otherwise
  health_factor = health_percent / 100
  breach_penalty = critical_breaches * 0.05
```

**Saldırı Görevi:**
```
score = 1.0 if target_destroyed
      = damage_dealt / max_health otherwise
```

### Combat Effectiveness

```
effectiveness = 0.5 * survival_rate +
                0.3 * avg_health +
                0.2 * normalized_damage_dealt
```

### Efficiency

```
efficiency = 0.6 * energy_score + 0.4 * formation_score

where:
  energy_score = max(0, 1 - energy_per_drone / 1000)
  formation_score = max(0, 1 - formation_spread / 20)
```

### Overall Score

```
overall = 0.35 * mission_success +
          0.25 * combat_effectiveness +
          0.15 * efficiency +
          0.15 * robustness +
          0.10 * formation_quality
```

---

## 🏗️ Proje Yapısı

```
swarm_defense_platform/
│
├── core/
│   ├── drone.py              # Drone dinamik modeli
│   ├── swarm.py              # Swarm yönetimi
│   ├── environment.py        # Simülasyon ortamı
│   └── ground_asset.py       # Kara hedef modeli
│
├── algorithms/
│   ├── base.py               # Temel algoritma sınıfı
│   ├── boids.py              # Boids algoritması
│   ├── potential_field.py    # Potansiyel alan
│   ├── formation.py          # Formasyon kontrolü
│   └── simple_rl.py          # RL-based
│
├── scenarios/
│   └── three_swarm_battle.py # 3-swarm savaş senaryosu
│
├── metrics/
│   ├── evaluator.py          # Performans değerlendirici
│   └── visualizer.py         # Görselleştirme araçları
│
├── main.py                   # Ana program
├── requirements.txt          # Bağımlılıklar
└── README.md                 # Bu dosya
```

---

## 🔧 Özelleştirme

### Yeni Algoritma Ekleme

```python
# algorithms/my_algorithm.py

from algorithms.base import SwarmAlgorithm
import numpy as np

class MyAlgorithm(SwarmAlgorithm):
    def get_name(self) -> str:
        return "MyAlgorithm"

    def compute_actions(self, swarm, environment_state, dt):
        num_drones = len(swarm.drones)
        actions = np.zeros((num_drones, 3))

        # Algoritmanızı buraya implementasyon
        for i, drone in enumerate(swarm.drones):
            if drone.state.active:
                # Hız komutunu hesapla
                actions[i] = your_control_logic(drone, environment_state)

        return actions
```

### Senaryo Parametrelerini Değiştirme

```python
# scenarios/three_swarm_battle.py içinde

# Drone sayısını değiştir
num_drones = 6  # Her swarm için

# Başlangıç pozisyonlarını ayarla
blue_positions = self._generate_defensive_positions(
    center=self.asset1.position,
    radius=30.0,  # Savunma yarıçapı
    num_drones=6,
    altitude=15.0  # Başlangıç yüksekliği
)

# Çarpışma hasar oranını ayarla
self.env = BattleEnvironment(
    combat_damage_rate=0.20  # Saniye başına hasar
)
```

---

## 📚 Akademik Kullanım

### Araştırma Amaçları

Bu platform şunlar için kullanılabilir:

1. **Algoritma Karşılaştırması**: Farklı swarm algoritmalarının performans analizi
2. **Savunma Stratejileri**: Hava-hava ve hava-kara savunma taktiklerinin test edilmesi
3. **Multi-Agent Sistemler**: Çoklu ajan koordinasyonu araştırması
4. **Simülasyon Çalışmaları**: ROS ve PX4'e geçmeden önce algoritma validasyonu

### Makale/Rapor Kullanımı

Platform çıktıları IEEE formatında akademik raporlarda kullanılabilir:

**Önerilen Bölüm Yapısı:**
1. Introduction
2. Background & Related Work
3. System Model & Methodology
4. Experimental Setup
5. Results & Analysis
6. Discussion
7. Conclusion & Future Work

**Results Bölümü için:**
- `metrics_comparison.png`: Algoritma performans grafikleri
- `history.png`: Zaman serisi analizi
- JSON dosyaları: İstatistiksel analiz için ham veri

---

## 🛡️ Güvenlik ve Etik

**ÖNEMLİ:** Bu platform:

✅ **İÇİN tasarlanmıştır:**
- Akademik araştırma
- Savunma algoritmaları geliştirme
- Simülasyon tabanlı analiz
- Eğitim amaçlı kullanım

❌ **İÇİN TASARLANMAMIŞTIR:**
- Gerçek saldırı sistemleri
- Operasyonel silahlı sistemler
- Otonom silah platformları

Tüm kullanımlar etik kurallara ve yerel yasalara uygun olmalıdır.

---

## 🤝 Katkıda Bulunma

Yeni algoritmalar, metrikler veya senaryolar eklemek için:

1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/YeniAlgoritma`)
3. Değişikliklerinizi commit edin
4. Branch'inizi push edin
5. Pull Request açın

---

## 📖 Referanslar

### Swarm Algorithms
- Reynolds, C. W. (1987). "Flocks, herds and schools: A distributed behavioral model"
- Olfati-Saber, R. (2006). "Flocking for multi-agent dynamic systems"
- Oh, K. K., et al. (2015). "A survey of multi-agent formation control"

### Multi-Agent Systems
- Buşoniu, L., et al. (2008). "A comprehensive survey of multiagent reinforcement learning"
- Dorigo, M., & Birattari, M. (2010). "Swarm intelligence"

---

## 📄 Lisans

Bu proje akademik ve araştırma amaçlıdır. Ticari kullanım için lütfen iletişime geçin.

---

## 📧 İletişim

Sorular veya öneriler için:
- GitHub Issues kullanın
- Akademik işbirlikleri için e-posta ile iletişime geçin

---

## 🎓 Akademik Atıf

Bu platformu araştırmanızda kullanırsanız, lütfen atıf yapın:

```
@software{swarm_defense_platform,
  title={Swarm Defense Platform: Multi-Swarm Battle Simulation for Algorithm Comparison},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/swarm-defense-platform}
}
```

---

**Geliştirici Notu:** Platform aktif geliştirilmektedir. Yeni özellikler ve algoritmalar eklenmeye devam edilecektir.

Son Güncelleme: 2025-01-27
