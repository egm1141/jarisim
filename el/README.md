# J.A.R.V.I.S - Hand Control & AI Assistant 🚀

Bu proje, el hareketleri ve sesli komutlar ile bilgisayarınızı kontrol etmenizi sağlayan, fütüristik bir yapay zeka asistanıdır. Tony Stark'ın JARVIS sisteminden ilham alınarak geliştirilmiştir.

![JARVIS HUD Overlay](https://img.shields.io/badge/UI-Futuristic_HUD-blue)
![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ Özellikler

- **🖐️ Gelişmiş El Kontrolü:** Fare hareketi, tıklama, kaydırma (scroll) ve pencereler arası geçiş (Alt-Tab).
- **🗣️ Sesli Asistan:** Google Search, YouTube, Spotify, Uygulama açma ve sistem komutları için Türkçe sesli destek.
- **🧱 Blok Modu (3D İnşa):** Havada 3D neon küpler inşa etme ve çift el etkileşimi ile temizleme.
- **🖥️ İleri Seviye HUD:** Gerçek zamanlı görsel efektler ve fütüristik tarama çizgileri.
- **🛡️ Başlangıçta Çalıştırma:** Windows başlangıcına otomatik eklenme özelliği.

## 🛠️ Kurulum

1.  Bilgisayarınızda **Python** yüklü olduğundan emin olun.
2.  Bu depoyu indirin:
    ```bash
    git clone https://github.com/kullaniciadin/jarvis.git
    cd jarvis
    ```
3.  Gerekli kütüphaneleri yükleyin:
    ```bash
    pip install -r requirements.txt
    ```
4.  Uygulamayı çalıştırın:
    ```bash
    python jarvis.py
    ```

## 🎮 Kullanım Rehberi

### El Hareketleri
| Hareket | Eylem |
| :--- | :--- |
| **İşaret Parmağı Havada** | Fareyi Hareket Ettir |
| **İşaret + Orta Parmak Havada** | Sol Tık |
| **Yumruk Yapma** | Sağ Tık |
| **Avuç Açma (Aşağı/Yukarı)** | Sayfayı Kaydır (Scroll) |
| **Baş Parmak + İşaret Parmağı** | Alt-Tab (Pencere Değiştir) |

### 🟦 Blok Modu (3D İnşa)
- **Modu Aç:** "Blok modu" sesli komutunu verin.
- **İnşa Et:** İşaret ve baş parmağınızı birleştirip (Pinch) 3 saniye bekleyin.
- **Sil:** Diğer elinizi tamamen (5 parmak) açın.

### 🎙️ Bazı Sesli Komutlar
- "Google'da [Arama Terimi] ara"
- "YouTube'da [Video Adı] aç"
- "Saat kaç?", "Bugün günlerden ne?"
- "Not defterini aç", "Spotify'ı başlat"
- "Sesli komut modu" (El takibini kapatır)
- "El modu" (El takibini açar)

## 📦 Gereksinimler
- Web Kamerası (El takibi için)
- Mikrofon (Sesli komutlar için)
- İnternet Bağlantısı (Ses sentezi ve tanıma için)

---

*Bu proje Egemen tarafından geliştirilmiştir. Keyifli kullanımlar efendim!*
