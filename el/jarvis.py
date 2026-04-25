import subprocess
import sys

# Eksik kütüphaneleri otomatik yükleme
def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

try:
    import psutil
except ImportError:
    install('psutil')
    import psutil

try:
    import wikipedia
except ImportError:
    install('wikipedia')
    import wikipedia

import cv2 
import mediapipe as mp
import pyautogui
import numpy as np
import time
import threading
import random
import asyncio
import edge_tts
import pygame
import speech_recognition as sr
import subprocess
import os
import webbrowser
import datetime
import math
import tempfile
import sys
import winreg

try:
    import pywhatkit
except Exception:
    pywhatkit = None

import requests
import feedparser
import ssl
import certifi
import ctypes

# Wikipedia dilini Türkçe yapalım
wikipedia.set_lang("tr")

# SSL Sertifika hatası için tam çözüm (Doğrulamayı esnetiyoruz)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

os.environ['SSL_CERT_FILE'] = certifi.where()

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# Ses sistemini daha güvenli başlat
try:
    pygame.mixer.quit() # Varsa eskisini kapat
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
except Exception as e:
    print(f"Ses sistemi başlatılamadı: {e}")

hand_was_detected = False
hand_control_enabled = True
block_mode_active = False
voxels = []
last_block_time = 0
BLOCK_COOLDOWN = 1.0  # 3 saniye dolduktan sonra bekleme süresi
pinch_timer_start = 0
pinch_active = False
PINCH_HOLD_TIME = 3.0

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

pose = mp_pose.Pose(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Nabız için değişkenler
heart_rate_samples = []
bpm_history = []
last_bpm = 0
bpm_timer = time.time()

# Duruş uyarısı için değişkenler
posture_check_timer = time.time()
slouch_count = 0
POSTURE_WARNED = False

SCREEN_W, SCREEN_H = pyautogui.size()

SMOOTHING = 5
prev_x, prev_y = 0, 0

CLICK_COOLDOWN = 0.5
last_click_time = 0

ALT_TAB_COOLDOWN = 1.0
last_alt_tab_time = 0

scroll_anchor_y = None
SCROLL_DEAD_ZONE = 0.03
SCROLL_SPEED = 150

VOICE = "tr-TR-AhmetNeural"

recognizer = sr.Recognizer()
microphone = sr.Microphone(device_index=1)

jarvis_listening = False
jarvis_status = "HAZIR"
jarvis_last_text = ""
def turkish_to_english(text):
    """OpenCV'nin putText fonksiyonu Türkçe karakter desteklemediği için çevrim yapar."""
    mapping = {
        'ı': 'i', 'İ': 'I', 'ş': 's', 'Ş': 'S', 'ğ': 'g', 'Ğ': 'G', 
        'ü': 'u', 'Ü': 'U', 'ö': 'o', 'Ö': 'O', 'ç': 'c', 'Ç': 'C'
    }
    for search, replace in mapping.items():
        text = text.replace(search, replace)
    return text

jarvis_reminders = [] # (time, text)
MAX_LOG = 8
jarvis_log = []
frame_count = 0
wake_word_enabled = True

# SES TANIMA (SPEAKER ID) DEĞİŞKENLERİ
USER_VOICE_MODEL_FILE = "user_voice_model.npy"
USER_DATA_FILE = "user_data.json"
user_voice_signature = None
last_heard_signature = None
user_name = "Efendim"

def load_user_data():
    global user_voice_signature, user_name
    if os.path.exists(USER_VOICE_MODEL_FILE):
        try:
            user_voice_signature = np.load(USER_VOICE_MODEL_FILE)
            print("[JARVIS] Ses modeli yüklendi.")
        except Exception:
            pass
    
    if os.path.exists(USER_DATA_FILE):
        try:
            import json
            with open(USER_DATA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                user_name = data.get("name", "Efendim")
                print(f"[JARVIS] Kullanıcı adı yüklendi: {user_name}")
        except Exception:
            pass

def save_user_data():
    import json
    with open(USER_DATA_FILE, "w", encoding="utf-8") as f:
        json.dump({"name": user_name}, f, ensure_ascii=False, indent=4)

def extract_voice_signature(audio_data):
    """Ses verisinden FFT tabanlı bir parmak izi çıkarır."""
    try:
        raw_data = audio_data.get_raw_data(convert_rate=16000, convert_width=2)
        audio_np = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
        
        # FFT Hesapla
        fft_data = np.abs(np.fft.rfft(audio_np))
        # Normalizasyon
        if np.max(fft_data) > 0:
            fft_data = fft_data / np.max(fft_data)
        
        # Sadece insan sesi frekanslarına odaklan (0-4000Hz arası)
        # 16kHz sampling rate için rfft'de n/2 + 1 bin vardır.
        # Her bin 16000 / len(audio_np) Hz temsil eder.
        return fft_data[:2000] # Basitlik için ilk 2000 bin
    except Exception:
        return None

def compare_signatures(sig1, sig2):
    """İki ses imzası arasındaki benzerliği (Cosine Similarity) hesaplar."""
    if sig1 is None or sig2 is None: return 0
    
    # Boyutları eşitle (kırpma)
    min_len = min(len(sig1), len(sig2))
    s1, s2 = sig1[:min_len], sig2[:min_len]
    
    dot = np.dot(s1, s2)
    norm1 = np.linalg.norm(s1)
    norm2 = np.linalg.norm(s2)
    
    if norm1 == 0 or norm2 == 0: return 0
    return dot / (norm1 * norm2)

# Duvar kağıdı görselleri (Hava durumuna göre)
WALLPAPERS = {
    "Clear": "https://images.unsplash.com/photo-1506744038136-46273834b3fb?q=80&w=1920",
    "Clouds": "https://images.unsplash.com/photo-1449034446853-66c86144b0ad?q=80&w=1920",
    "Rain": "https://images.unsplash.com/photo-1515694346937-94d85e41e6f0?q=80&w=1920",
    "Snow": "https://images.unsplash.com/photo-1491002052546-bf38f186af56?q=80&w=1920",
    "Mist": "https://images.unsplash.com/photo-1487621167305-5d248087c724?q=80&w=1920",
    "Default": "https://images.unsplash.com/photo-1451187580459-43490279c0fa?q=80&w=1920"
}

def set_wallpaper_from_url(url):
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            tmp_path = os.path.join(tempfile.gettempdir(), "jarvis_wallpaper.jpg")
            with open(tmp_path, 'wb') as f:
                f.write(response.content)
            # Windows API kullanarak duvar kağıdını değiştir (SPI_SETDESKWALLPAPER)
            ctypes.windll.user32.SystemParametersInfoW(20, 0, tmp_path, 3)
            return True
    except Exception as e:
        print(f"Duvar kağıdı değiştirme hatası: {e}")
    return False

tts_lock = threading.Lock()


def jarvis_speak(text):
    global jarvis_status, jarvis_last_text
    jarvis_last_text = text
    jarvis_log.append(("JARVIS", text))
    if len(jarvis_log) > MAX_LOG:
        jarvis_log.pop(0)
    jarvis_status = "KONUSUYOR"
    print(f"[JARVIS] {text}")
    with tts_lock:
        try:
            tmp = os.path.join(tempfile.gettempdir(), "jarvis_tts.mp3")
            asyncio.run(_tts_generate(text, tmp))
            pygame.mixer.music.load(tmp)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
            pygame.mixer.music.unload()
        except Exception as e:
            print(f"TTS hata: {e}")
    jarvis_status = "HAZIR"


async def _tts_generate(text, path):
    communicate = edge_tts.Communicate(text, VOICE)
    await communicate.save(path)


def get_weather(city="Buca,Izmir"):
    try:
        # 'm' parametresi Celsius (Metric) birimini zorlar
        url = f"https://wttr.in/{city}?m&format=%C+%t&lang=tr"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return response.text.strip()
    except Exception as e:
        print(f"Hava durumu hatası: {e}")
    return None


def get_news():
    # TRT Haber URL'leri değişmiş (.al yerine .rss)
    sources = [
        "https://www.trthaber.com/manset_articles.rss",
        "https://www.aa.com.tr/tr/rss/default?cat=guncel"
    ]
    
    for url in sources:
        try:
            feed = feedparser.parse(url)
            if feed.entries:
                headlines = []
                for entry in feed.entries[:5]:
                    headlines.append(entry.title)
                return headlines
        except Exception as e:
            print(f"Haber kaynağı hatası ({url}): {e}")
            continue
    return []


def get_crypto_price(symbol="BTCUSDT"):
    try:
        url = f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return float(data['price'])
    except Exception:
        pass
    return None

def get_currency_rate(base="USD"):
    try:
        # Ücretsiz bir döviz kuru API'si (Örn: exchangerate-api.com)
        url = f"https://api.exchangerate-api.com/v4/latest/{base}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data['rates']['TRY']
    except Exception:
        pass
    return None


def process_command(command):
    global hand_control_enabled
    cmd = command.lower().strip()

    if any(w in cmd for w in ["merhaba", "selam", "hey"]):
        jarvis_speak("Merhaba efendim. Size nasıl yardımcı olabilirim?")
        return
    if any(w in cmd for w in ["saat kaç", "saat kac", "saati söyle"]):
        now = datetime.datetime.now().strftime("%H:%M")
        jarvis_speak(f"Saat şu an {now} efendim.")
        return
    if any(w in cmd for w in ["tarih", "bugün günlerden", "gün ne", "gun ne"]):
        today = datetime.datetime.now().strftime("%d %B %Y %A")
        jarvis_speak(f"Bugün {today} efendim.")
        return

    if any(w in cmd for w in ["hava durumu", "hava nasıl", "sıcaklık"]):
        jarvis_speak("İzmir Buca için güncel verileri Celsius cinsinden kontrol ediyorum efendim.")
        weather = get_weather("Buca,Izmir")
        if weather:
            jarvis_speak(f"Buca'da şu an hava {weather}. Celsius biriminde ölçülmüştür efendim.")
        else:
            jarvis_speak("Hava durumu bilgilerine şu an ulaşamıyorum efendim.")
        return

    if "mgm" in cmd and any(w in cmd for w in ["aç", "sayfa", "site"]):
        webbrowser.open("https://www.mgm.gov.tr/tahmin/il-ve-ilceler.aspx?il=%C4%B0zmir&ilce=Buca")
        jarvis_speak("MGM Buca özel tahmin sayfasını açıyorum efendim.")
        return

    if any(w in cmd for w in ["haberler", "gündem", "neler oluyor"]):
        jarvis_speak("Günün öne çıkan haberlerini getiriyorum efendim.")
        news = get_news()
        if news:
            jarvis_speak("İşte son başlıklar:")
            for i, title in enumerate(news):
                jarvis_speak(f"{i+1}. {title}")
            jarvis_speak("Detaylar için TRT Haber'e bakabilirsiniz efendim.")
        else:
            jarvis_speak("Haber kaynaklarına şu an bağlanamıyorum efendim.")
        return
    if any(w in cmd for w in ["google", "ara", "arama yap"]):
        query = cmd
        for w in ["google", "jarvis", "ara", "arama yap", "'da", "de", "da"]:
            query = query.replace(w, "")
        query = query.strip()
        if query:
            webbrowser.open(f"https://www.google.com/search?q={query}")
            jarvis_speak(f"{query} için arama yapıyorum efendim.")
        else:
            jarvis_speak("Ne aramamı istersiniz efendim?")
        return
    if any(w in cmd for w in ["youtube", "video"]):
        query = cmd
        for w in ["youtube", "jarvis", "video", "aç", "ac", "'ta", "ta", "da", "de"]:
            query = query.replace(w, "")
        query = query.strip()
        if query:
            webbrowser.open(f"https://www.youtube.com/results?search_query={query}")
            jarvis_speak(f"YouTube'da {query} arıyorum efendim.")
        else:
            webbrowser.open("https://www.youtube.com")
            jarvis_speak("YouTube'u açıyorum efendim.")
        return
    if any(w in cmd for w in ["not defteri", "notepad"]):
        subprocess.Popen("notepad.exe")
        jarvis_speak("Not defterini açıyorum efendim.")
        return
    if any(w in cmd for w in ["hesap makinesi", "calculator"]):
        subprocess.Popen("calc.exe")
        jarvis_speak("Hesap makinesini açıyorum efendim.")
        return
    if any(w in cmd for w in ["dosya gezgini", "explorer", "dosyalar"]):
        subprocess.Popen("explorer.exe")
        jarvis_speak("Dosya gezginini açıyorum efendim.")
        return
    if any(w in cmd for w in ["müzik", "muzik", "spotify"]):
        try:
            os.startfile("spotify:")
            jarvis_speak("Spotify açılıyor efendim.")
        except Exception:
            jarvis_speak("Spotify bulunamadı efendim.")
        return
    if any(w in cmd for w in ["kapat", "sistemi kapat", "bilgisayarı kapat"]):
        jarvis_speak("Sistemi kapatmak üzere. İyi geceler efendim.")
        os.system("shutdown /s /t 10")
        return
    if any(w in cmd for w in ["iptal", "kapatma iptal"]):
        os.system("shutdown /a")
        jarvis_speak("Kapatma işlemi iptal edildi efendim.")
        return
    if any(w in cmd for w in ["nasılsın", "nasilsin", "iyi misin"]):
        jarvis_speak("Ben bir yapay zekayım efendim ama sizin için her zaman hazırım.")
        return
    if any(w in cmd for w in ["sen kimsin", "kimsin", "adın ne", "adin ne"]):
        jarvis_speak("Ben JARVIS. Just A Rather Very Intelligent System. Sizin kişisel yapay zeka asistanınızım efendim.")
        return
    if any(w in cmd for w in ["teşekkür", "sağ ol", "sag ol"]):
        jarvis_speak("Rica ederim efendim. Her zaman hizmetinizdeyim.")
        return
    if any(w in cmd for w in ["görüşürüz", "hoşça kal", "bye"]):
        jarvis_speak("Görüşürüz efendim. İyi günler dilerim.")
        return
    if any(w in cmd for w in ["ekranı kilitle", "kilitle", "lock"]):
        os.system("rundll32.exe user32.dll,LockWorkStation")
        jarvis_speak("Ekran kilitleniyor efendim.")
        return
    if any(w in cmd for w in ["ses aç", "sesi aç", "ses ac"]):
        pyautogui.press("volumeup", presses=5)
        jarvis_speak("Ses seviyesini artırıyorum efendim.")
        return
    if any(w in cmd for w in ["ses kıs", "sesi kıs", "ses kis"]):
        pyautogui.press("volumedown", presses=5)
        jarvis_speak("Ses seviyesini düşürüyorum efendim.")
        return
    if any(w in cmd for w in ["sessize al", "sessiz", "mute"]):
        pyautogui.press("volumemute")
        jarvis_speak("Ses kapatıldı efendim.")
        return

    if any(w in cmd for w in ["el modu", "el modunu aç", "el modunu aktif et"]):
        hand_control_enabled = True
        jarvis_speak("El modu aktif edildi efendim. Fareyi artık elinizle kontrol edebilirsiniz.")
        return

    if any(w in cmd for w in ["sesli komut modu", "el modunu kapat", "el modunu devre dışı bırak"]):
        hand_control_enabled = False
        jarvis_speak("El modu kapatıldı efendim. Kontrol tamamen sesli komutlarda.")
        return

    if any(w in cmd for w in ["blok modu", "blok modunu aç"]):
        global block_mode_active
        block_mode_active = not block_mode_active
        if block_mode_active:
            jarvis_speak("Blok modu aktif edildi efendim. Havada inşa etmeye başlayabilirsiniz.")
        else:
            jarvis_speak("Blok modu kapatıldı efendim.")
        return

    if any(w in cmd for w in ["hatırlat", "hatirlat", "zamanlayıcı", "alarm"]):
        # Örn: "5 dakika sonra çayı hatırlat"
        import re
        minute_match = re.search(r'(\d+)\s+dakika', cmd)
        second_match = re.search(r'(\d+)\s+saniye', cmd)
        
        seconds = 0
        if minute_match: seconds += int(minute_match.group(1)) * 60
        if second_match: seconds += int(second_match.group(1))
        
        task = cmd.replace("hatırlat", "").replace("hatirlat", "")
        for w in ["dakika", "saniye", "sonra", "jarvis"]:
            task = task.replace(w, "")
        task = task.strip()
        
        if seconds > 0:
            target_time = time.time() + seconds
            jarvis_reminders.append((target_time, task if task else "Zaman doldu"))
            jarvis_speak(f"Pekala efendim, {seconds // 60} dakika {seconds % 60} saniye sonra size '{task}' konusunu hatırlatacağım.")
        else:
            jarvis_speak("Ne kadar süre sonra hatırlatmamı istersiniz efendim?")
        return

    if any(w in cmd for w in ["ekran görüntüsü", "screenshot", "ekranı çek"]):
        take_screenshot()
        return

    # WIKIPEDIA / BİLGİ ARAMASI (Özellik 2)
    if any(w in cmd for w in ["nedir", "kimdir", "hakkında bilgi ver", "oku"]):
        query = cmd.replace("nedir", "").replace("kimdir", "").replace("hakkında bilgi ver", "").replace("oku", "").replace("jarvis", "").strip()
        if query:
            jarvis_speak(f"{query} konusunu araştırıyorum efendim.")
            try:
                # Önce Wikipedia araması yapalım
                search_results = wikipedia.search(query)
                if search_results:
                    summary = wikipedia.summary(search_results[0], sentences=2)
                    jarvis_speak(summary)
                else:
                    jarvis_speak(f"{query} hakkında bir sonuç bulamadım efendim.")
            except Exception:
                jarvis_speak(f"{query} hakkında istediğiniz bilgileri toplarken bir sorun oluştu.")
        return

    # SİSTEM DURUMU / PİS (Özellik 1)
    if any(w in cmd for w in ["sistem durumu", "bilgisayar nasıl", "pc durumu", "durum raporu"]):
        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent
        battery = psutil.sensors_battery()
        bat_msg = f"Piliniz %{battery.percent} seviyesinde." if battery else "Güç durumu bilgisine ulaşılamadı."
        jarvis_speak(f"Efendim, sistem gayet stabil. İşlemci kullanımı %{cpu}, bellek kullanımı %{ram}. {bat_msg}")
        return

    # DİNAMİK DUVAR KAĞIDI (Özellik 4)
    if any(w in cmd for w in ["duvar kağıdı", "tema", "arkaplan"]):
        jarvis_speak("Hemen hava durumuna uygun bir tema ayarlıyorum efendim.")
        weather = get_weather()
        condition = "Default"
        if weather:
            if "Güneşli" in weather or "Açık" in weather: condition = "Clear"
            elif "Bulutlu" in weather or "Kapalı" in weather: condition = "Clouds"
            elif "Yağmurlu" in weather: condition = "Rain"
            elif "Kar" in weather: condition = "Snow"
            elif "Sis" in weather: condition = "Mist"
        
        url = WALLPAPERS.get(condition, WALLPAPERS["Default"])
        if set_wallpaper_from_url(url):
            jarvis_speak("Duvar kağıdı güncellendi. Yeni bir görünüm her zaman iyidir.")
        else:
            jarvis_speak("Maalesef duvar kağıdını şu an değiştiremiyorum efendim.")
        return

    if any(w in cmd for w in ["blokları temizle", "her şeyi sil", "ekranı temizle"]):
        global voxels
        voxels = []
        jarvis_speak("Tüm bloklar temizlendi efendim.")
        return

    if any(w in cmd for w in ["çalışma modu", "çalışma moduna geç", "calisma modu"]):
        jarvis_speak("Çalışma modu aktif ediliyor efendim. Antigravity sayfası açılıyor ve şarkınız başlatılıyor. Başarılar dilerim.")
        webbrowser.open("https://xkcd.com/353/")
        song_name = "dünyanın en güzel kızı"
        if pywhatkit:
            try:
                pywhatkit.playonyt(song_name)
            except Exception:
                # pywhatkit hata verirse tarayıcıdan manuel ara
                webbrowser.open(f"https://www.youtube.com/results?search_query={song_name}")
        else:
            # pywhatkit yoksa doğrudan tarayıcıyı kullan
            webbrowser.open(f"https://www.youtube.com/results?search_query={song_name}")
        return

    # --- YENİ EKLENEN ÖZELLİKLER ---

    # 1. FİNANS VE EKONOMİ
    if any(w in cmd for w in ["dolar", "usd"]):
        rate = get_currency_rate("USD")
        if rate:
            jarvis_speak(f"Efendim, şu an 1 Dolar yaklaşık {rate:.2f} Türk Lirası seviyesinde.")
        else:
            jarvis_speak("Döviz kurlarına şu an ulaşamıyorum efendim.")
        return

    if any(w in cmd for w in ["euro", "avro"]):
        rate = get_currency_rate("EUR")
        if rate:
            jarvis_speak(f"Efendim, şu an 1 Euro yaklaşık {rate:.2f} Türk Lirası seviyesinde.")
        else:
            jarvis_speak("Döviz kurlarına şu an ulaşamıyorum efendim.")
        return

    if any(w in cmd for w in ["bitcoin", "btc"]):
        price = get_crypto_price("BTCUSDT")
        if price:
            jarvis_speak(f"Bitcoin şu an {int(price)} Dolar civarında işlem görüyor efendim.")
        else:
            jarvis_speak("Kripto piyasası verilerine şu an ulaşamıyorum.")
        return

    # 2. İLERİ SEVİYE SİSTEM KONTROLÜ
    if any(w in cmd for w in ["çöp kutusunu boşalt", "çöpü temizle", "copu temizle"]):
        try:
            # SHEmptyRecycleBinW (None, None, SHERB_NOCONFIRMATION = 1 | SHERB_NOPROGRESSUI = 2 | SHERB_NOSOUND = 4)
            ctypes.windll.shell32.SHEmptyRecycleBinW(None, None, 1 | 2 | 4)
            jarvis_speak("Geri dönüşüm kutusu tertemiz edildi efendim.")
        except Exception:
            jarvis_speak("Çöp kutusunu boşaltırken bir sorun çıktı.")
        return

    # 6. EĞLENCE VE RASTGELE
    if any(w in cmd for w in ["yazı tura", "yazı mı tura mı"]):
        sonuc = random.choice(["Yazı", "Tura"])
        jarvis_speak(f"Parayı attım efendim... Sonuç: {sonuc}!")
        return

    if any(w in cmd for w in ["şaka yap", "espiri yap", "saka yap"]):
        sakalar = [
            "Adamın biri gülmüş, bahçeye dikmişler.",
            "Geçen gün bir taksi çevirdim, hala dönüyor.",
            "Canın neden sıkkın? - Çünkü içimde bir sıkıntı var.",
            "Sinemada on dakika ara dediler, aradım aradım açmadı."
        ]
        jarvis_speak(random.choice(sakalar))
        return

    if any(w in cmd for w in ["ilginç bilgi", "faydalı bir şey söyle", "bilgi ver"]):
        bilgiler = [
            "Karıncalar uyumazlar.",
            "Dünyanın en uzun nehri Nil değil, Amazon nehridir.",
            "İnsan vücudundaki en güçlü kas dildir.",
            "Bal asla bozulmayan tek gıdadır.",
            "Ahtapotların üç tane kalbi vardır."
        ]
        jarvis_speak(random.choice(bilgiler))
        return

    # --- ÖZELLİK: SES TANIMA VE İSİM ÖĞRENME ---
    if any(w in cmd for w in ["adım", "adim", "ismin ne", "ismini söyle"]):
        # Örn: "Adım Ahmet" -> "Ahmet"
        new_name = cmd.replace("adım", "").replace("adim", "").replace("ismin ne", "").replace("ismini söyle", "").replace("jarvis", "").strip()
        if new_name:
            global user_name
            user_name = new_name.capitalize()
            save_user_data()
            jarvis_speak(f"Memnun oldum {user_name}. Size artık böyle hitap edeceğim.")
        else:
            jarvis_speak("Adınızı söylemediniz efendim. Adınız nedir?")
        return

    if any(w in cmd for w in ["sesimi öğren", "sesimi tanıt", "sesimi kaydet"]):
        if last_heard_signature is not None:
            user_voice_signature = last_heard_signature
            np.save(USER_VOICE_MODEL_FILE, user_voice_signature)
            jarvis_speak(f"Sesinizi başarıyla öğrendim {user_name}. Artık sizi sesinizden tanıyabilirim.")
        else:
            jarvis_speak("Sesinizi analiz edemedim, lütfen tekrar deneyin.")
        return

    if any(w in cmd for w in ["ben kimim", "sesimi tanı"]):
        if user_voice_signature is None:
            jarvis_speak("Henüz sesinizi tanımıyorum efendim. Önce 'sesimi öğren' diyerek bana kendinizi tanıtmalısınız.")
        else:
            similarity = compare_signatures(user_voice_signature, last_heard_signature)
            print(f"[DEBUG] Ses benzerliği: {similarity}")
            if similarity > 0.85: # %85 benzerlik eşiği
                jarvis_speak(f"Siz benim efendim, yani {user_name} Bey'siniz. Sizin sesinizi nerede olsa tanırım.")
            else:
                jarvis_speak("Sesinizi birine benzettim ama tam çıkaramadım. Siz kimsiniz yabancı?")
        return

    jarvis_speak(f"Üzgünüm efendim, '{command}' komutunu anlayamadım. Başka bir şey deneyin.")


def listen_loop():
    global jarvis_listening, jarvis_status
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)

    while True:
        if not jarvis_listening:
            time.sleep(0.1)
            continue

        jarvis_status = "DINLIYOR"
        try:
            with microphone as source:
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=8)
            jarvis_status = "ISLIYOR"

            # Ses imzasını komut işlenmeden ÖNCE çıkart (ben kimim? için şart)
            global last_heard_signature
            last_heard_signature = extract_voice_signature(audio)

            text = recognizer.recognize_google(audio, language="tr-TR")
            jarvis_log.append(("SİZ", text))
            if len(jarvis_log) > MAX_LOG:
                jarvis_log.pop(0)
            print(f"[SİZ] {text}")
            process_command(text)
        except sr.WaitTimeoutError:
            jarvis_status = "HAZIR"
        except sr.UnknownValueError:
            jarvis_speak("Anlayamadım efendim, tekrar söyler misiniz?")
        except sr.RequestError:
            jarvis_speak("İnternet bağlantısı sorunu var efendim.")
            jarvis_status = "HAZIR"
        except Exception:
            jarvis_status = "HAZIR"

        jarvis_listening = False
        jarvis_status = "HAZIR"


def reminder_thread():
    global jarvis_reminders
    while True:
        now = time.time()
        for r in jarvis_reminders[:]:
            if now >= r[0]:
                jarvis_speak(f"Efendim, hatırlatmanız var: {r[1]}")
                jarvis_reminders.remove(r)
        time.sleep(1)


def take_screenshot():
    folder = os.path.join(os.path.expanduser("~"), "Desktop", "Jarvis_Screenshots")
    if not os.path.exists(folder):
        os.makedirs(folder)
    filename = f"jarvis_snap_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    filepath = os.path.join(folder, filename)
    pyautogui.screenshot(filepath)
    jarvis_speak("Ekran görüntüsü alındı ve masaüstüne kaydedildi efendim.")


C_CYAN = (255, 200, 0)
C_ORANGE = (0, 140, 255)
C_BLUE = (255, 150, 0)
C_RED = (0, 0, 255)
C_GREEN = (0, 255, 100)
C_WHITE = (220, 220, 220)
C_DARK = (15, 15, 15)
C_GOLD = (0, 215, 255)
C_BLOCK_CYAN = (255, 255, 0)  # Parlayan Cam Göbeği (BGR)


def draw_arc(img, center, radius, start_deg, end_deg, color, thickness=2):
    cv2.ellipse(img, center, (radius, radius), 0, start_deg, end_deg, color, thickness, cv2.LINE_AA)

def get_cube_points(center, size=40):
    cx, cy, cz = center
    s = size // 2
    # 8 corners of the cube
    points = [
        [cx - s, cy - s, cz - s], [cx + s, cy - s, cz - s],
        [cx + s, cy + s, cz - s], [cx - s, cy + s, cz - s],
        [cx - s, cy - s, cz + s], [cx + s, cy - s, cz + s],
        [cx + s, cy + s, cz + s], [cx - s, cy + s, cz + s]
    ]
    return points

def draw_cube(img, center, size=40, color=(255, 255, 0), thickness=2):
    # Pseudo-3D projection (simplified)
    # Since we operate on a 2D frame, we use the Z from landmark slightly for perspective
    cx, cy, cz = center
    s = size // 2
    
    # Scale based on depth (cz is normalized Z around 0)
    scale = 1.0 - (cz * 2) 
    s = int(s * scale)
    
    # Vertices
    v = [
        (cx - s, cy - s), (cx + s, cy - s), (cx + s, cy + s), (cx - s, cy + s), # Front
        (cx - s + int(s*0.5), cy - s - int(s*0.5)), (cx + s + int(s*0.5), cy - s - int(s*0.5)), # Back top
        (cx + s + int(s*0.5), cy + s - int(s*0.5)), (cx - s + int(s*0.5), cy + s - int(s*0.5))  # Back bottom
    ]
    
    # Edges
    edges = [
        (0,1), (1,2), (2,3), (3,0), # Front face
        (4,5), (5,6), (6,7), (7,4), # Back face
        (0,4), (1,5), (2,6), (3,7)  # Connecting
    ]
    
    for e in edges:
        cv2.line(img, v[e[0]], v[e[1]], color, thickness, cv2.LINE_AA)


def draw_hud(frame, gesture_text):
    h, w, _ = frame.shape
    t = time.time()
    overlay = frame.copy()

    line_color = C_BLOCK_CYAN if block_mode_active else C_CYAN
    cv2.rectangle(overlay, (0, 0), (w, 55), C_DARK, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    cv2.line(frame, (0, 55), (w, 55), line_color, 1, cv2.LINE_AA)

    overlay2 = frame.copy()
    log_area_h = 30 * min(len(jarvis_log) + 1, MAX_LOG + 1) + 15
    cv2.rectangle(overlay2, (0, h - log_area_h), (w, h), C_DARK, -1)
    cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)
    cv2.line(frame, (0, h - log_area_h), (w, h - log_area_h), C_CYAN, 1, cv2.LINE_AA)

    label = "J.A.R.V.I.S // BLOK MODU" if block_mode_active else "J.A.R.V.I.S"
    cv2.putText(frame, label, (15, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_GOLD, 2, cv2.LINE_AA)

    pulse = int(abs(math.sin(t * 3)) * 80) + 175
    cv2.putText(frame, "//", (210, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (pulse, pulse // 2, 0), 2, cv2.LINE_AA)

    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, now_str, (240, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_WHITE, 1, cv2.LINE_AA)

    status_colors = {
        "HAZIR": C_GREEN,
        "DINLIYOR": (0, 255, 255),
        "KONUSUYOR": C_ORANGE,
        "ISLIYOR": C_GOLD,
    }
    s_color = status_colors.get(jarvis_status, C_CYAN)

    status_x = w - 200
    cv2.circle(frame, (status_x - 15, 33), 6, s_color, -1, cv2.LINE_AA)
    blink = int(abs(math.sin(t * 4)) * 8) + 8
    cv2.circle(frame, (status_x - 15, 33), blink, s_color, 1, cv2.LINE_AA)
    cv2.putText(frame, turkish_to_english(jarvis_status), (status_x, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, s_color, 2, cv2.LINE_AA)

    cx_r, cy_r = w - 45, 30
    r1 = 18
    a1 = int(t * 120) % 360
    draw_arc(frame, (cx_r, cy_r), r1, a1, a1 + 90, C_CYAN, 2)
    draw_arc(frame, (cx_r, cy_r), r1, a1 + 180, a1 + 270, C_ORANGE, 2)
    r2 = 12
    a2 = -int(t * 180) % 360
    draw_arc(frame, (cx_r, cy_r), r2, a2, a2 + 60, C_GOLD, 1)

    corners = [
        ((10, 60), (40, 60), (10, 60), (10, 90)),
        ((w - 40, 60), (w - 10, 60), (w - 10, 60), (w - 10, 90)),
        ((10, h - log_area_h - 30), (40, h - log_area_h - 30), (10, h - log_area_h - 30), (10, h - log_area_h)),
        ((w - 40, h - log_area_h - 30), (w - 10, h - log_area_h - 30), (w - 10, h - log_area_h - 30), (w - 10, h - log_area_h)),
    ]
    for (x1, y1), (x2, y2), (x3, y3), (x4, y4) in corners:
        cv2.line(frame, (x1, y1), (x2, y2), C_CYAN, 1, cv2.LINE_AA)
        cv2.line(frame, (x3, y3), (x4, y4), C_CYAN, 1, cv2.LINE_AA)

    overlay3 = frame.copy()
    cv2.rectangle(overlay3, (15, h - log_area_h + 5), (w - 15, h - 5), (30, 30, 30), -1)
    cv2.addWeighted(overlay3, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, "KOMUT GECMISI", (20, h - log_area_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GOLD, 1, cv2.LINE_AA)

    for i, (speaker, text) in enumerate(jarvis_log[-MAX_LOG:]):
        y_pos = h - log_area_h + 42 + i * 28
        clean_text = turkish_to_english(text[:70])
        if speaker == "JARVIS":
            cv2.putText(frame, f"> {clean_text}", (25, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GOLD, 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, f"  {clean_text}", (25, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_WHITE, 1, cv2.LINE_AA)

    gesture_label = {
        "MOVE": "FARE KONTROL",
        "CLICK": "SOL TIK",
        "FIST": "SAG TIK",
        "OPEN_HAND": "SCROLL",
        "ALT_TAB": "PENCERE GECIS",
        "UNKNOWN": "---",
        "---": "---",
    }
    g_text = gesture_label.get(gesture_text, gesture_text)

    box_w = 200
    box_x = w - box_w - 15
    box_y = 70

    overlay4 = frame.copy()
    cv2.rectangle(overlay4, (box_x, box_y), (box_x + box_w, box_y + 60), C_DARK, -1)
    cv2.addWeighted(overlay4, 0.7, frame, 0.3, 0, frame)
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + 60), C_CYAN, 1, cv2.LINE_AA)

    cv2.putText(frame, "HAREKET", (box_x + 10, box_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_CYAN, 1, cv2.LINE_AA)

    g_color = C_GREEN if g_text not in ["---"] else C_WHITE
    cv2.putText(frame, turkish_to_english(g_text), (box_x + 10, box_y + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, g_color, 2, cv2.LINE_AA)

    info_x = 15
    info_y = 70
    overlay5 = frame.copy()
    cv2.rectangle(overlay5, (info_x, info_y), (info_x + 200, info_y + 90), C_DARK, -1)
    cv2.addWeighted(overlay5, 0.7, frame, 0.3, 0, frame)
    cv2.rectangle(frame, (info_x, info_y), (info_x + 200, info_y + 90), C_CYAN, 1, cv2.LINE_AA)

    cv2.putText(frame, "KONTROLLER", (info_x + 8, info_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_CYAN, 1, cv2.LINE_AA)
    controls = ["V : Sesli Komut", "Q : Cikis"]
    for i, ctrl in enumerate(controls):
        cv2.putText(frame, turkish_to_english(ctrl), (info_x + 8, info_y + 40 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_WHITE, 1, cv2.LINE_AA)

    scan_y = 60 + int((t * 50) % (h - log_area_h - 60))
    alpha_line = 0.3
    line_overlay = frame.copy()
    cv2.line(line_overlay, (0, scan_y), (w, scan_y), C_CYAN, 1, cv2.LINE_AA)
    cv2.addWeighted(line_overlay, alpha_line, frame, 1 - alpha_line, 0, frame)

    # Posture ve BPM Bilgisi
    center_x = w // 2 - 70
    if "last_bpm" in globals() or True:
        cv2.putText(frame, f"NABIZ: {int(last_bpm)} BPM", (center_x, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_RED if last_bpm > 100 else C_GREEN, 2, cv2.LINE_AA)
        
        # Duruş Durumu
        p_status = "DURUS: IYI" if slouch_count < 15 else "DURUS: BOZUK"
        p_color = C_GREEN if slouch_count < 15 else C_RED
        cv2.putText(frame, turkish_to_english(p_status), (center_x, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, p_color, 2, cv2.LINE_AA)

    # ÖZELLİK 1: SİSTEM İZLEME HUD (CPU/RAM/BATTERY)
    cpu_p = psutil.cpu_percent()
    ram_p = psutil.virtual_memory().percent
    battery = psutil.sensors_battery()
    bat_p = battery.percent if battery else 100

    mon_x = 20
    mon_y = 180
    
    # CPU Çubuğu
    cv2.putText(frame, f"CPU [%{int(cpu_p)}]", (mon_x, mon_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GOLD, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (mon_x, mon_y + 10), (mon_x + 100, mon_y + 15), (50, 50, 50), -1)
    cv2.rectangle(frame, (mon_x, mon_y + 10), (mon_x + int(cpu_p), mon_y + 15), C_GOLD, -1)

    # RAM Çubuğu
    cv2.putText(frame, f"RAM [%{int(ram_p)}]", (mon_x, mon_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_CYAN, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (mon_x, mon_y + 45), (mon_x + 100, mon_y + 50), (50, 50, 50), -1)
    cv2.rectangle(frame, (mon_x, mon_y + 45), (mon_x + int(ram_p), mon_y + 50), C_CYAN, -1)

    # PİL Çubuğu
    cv2.putText(frame, f"PWR [%{int(bat_p)}]", (mon_x, mon_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GREEN if bat_p > 20 else C_RED, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (mon_x, mon_y + 80), (mon_x + 100, mon_y + 85), (50, 50, 50), -1)
    cv2.rectangle(frame, (mon_x, mon_y + 80), (mon_x + int(bat_p), mon_y + 85), C_GREEN if bat_p > 20 else C_RED, -1)

    # ÖZELLİK 5: GELİŞMİŞ HUD ANİMASYONLARI (Scanning Lines & Compass)
    # 1. Yanlarda küçük hareketli sensör çizgileri
    for s_y in range(150, h - 200, 40):
        offset = int(math.sin(t * 2 + s_y) * 10)
        cv2.line(frame, (w - 15, s_y + offset), (w, s_y + offset), C_CYAN, 1, cv2.LINE_AA)
        cv2.line(frame, (0, s_y - offset), (15, s_y - offset), C_CYAN, 1, cv2.LINE_AA)

    # 2. Orta-Alt Pusula Efekti
    cp_x, cp_y = w // 2, h - log_area_h - 40
    cv2.circle(frame, (cp_x, cp_y), 30, (40, 40, 40), 1, cv2.LINE_AA)
    rot = (t * 20) % 360
    for angle in range(0, 360, 45):
        rad = math.radians(angle + rot)
        x2 = cp_x + int(math.cos(rad) * 25)
        y2 = cp_y + int(math.sin(rad) * 25)
        cv2.line(frame, (cp_x, cp_y), (x2, y2), C_CYAN if angle == 0 else (100, 100, 100), 1, cv2.LINE_AA)

    return frame


def count_fingers(hand_landmarks):
    tips = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP,
    ]
    pips = [
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.PINKY_PIP,
    ]

    fingers_up = []
    for tip, pip_ in zip(tips, pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip_].y:
            fingers_up.append(True)
        else:
            fingers_up.append(False)

    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    thumb_up = thumb_tip.x < thumb_ip.x

    return thumb_up, fingers_up


def get_gesture(thumb_up, fingers_up):
    total = sum(fingers_up) + (1 if thumb_up else 0)

    if fingers_up[0] and not any(fingers_up[1:]) and not thumb_up:
        return "MOVE"
    if fingers_up[0] and fingers_up[1] and not fingers_up[2] and not fingers_up[3] and not thumb_up:
        return "CLICK"
    if total == 0:
        return "FIST"
    if total == 5:
        return "OPEN_HAND"
    if thumb_up and fingers_up[0] and not fingers_up[1] and not fingers_up[2] and not fingers_up[3]:
        return "ALT_TAB"

    return "UNKNOWN"


def draw_hand_effects(frame, hand_lm, gesture):
    h, w, _ = frame.shape
    t = time.time()

    skeleton_color = C_BLOCK_CYAN if block_mode_active else C_CYAN
    joint_color = C_BLOCK_CYAN if block_mode_active else C_GOLD

    mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS,
        mp_draw.DrawingSpec(color=skeleton_color, thickness=2, circle_radius=1),
        mp_draw.DrawingSpec(color=C_ORANGE, thickness=1))

    for lm in hand_lm.landmark:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 3, joint_color, -1, cv2.LINE_AA)

    index_tip = hand_lm.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    ix, iy = int(index_tip.x * w), int(index_tip.y * h)

    if gesture == "MOVE":
        cv2.circle(frame, (ix, iy), 12, C_GREEN, -1, cv2.LINE_AA)
        pulse = int(abs(math.sin(t * 5)) * 15) + 18
        cv2.circle(frame, (ix, iy), pulse, C_GREEN, 2, cv2.LINE_AA)
        cv2.circle(frame, (ix, iy), pulse + 8, C_GREEN, 1, cv2.LINE_AA)
        cv2.line(frame, (ix - 20, iy), (ix + 20, iy), C_GREEN, 1, cv2.LINE_AA)
        cv2.line(frame, (ix, iy - 20), (ix, iy + 20), C_GREEN, 1, cv2.LINE_AA)

    elif gesture == "CLICK":
        cv2.circle(frame, (ix, iy), 18, C_RED, 3, cv2.LINE_AA)
        cv2.circle(frame, (ix, iy), 8, C_RED, -1, cv2.LINE_AA)

    elif gesture == "OPEN_HAND":
        wrist = hand_lm.landmark[mp_hands.HandLandmark.WRIST]
        wx, wy = int(wrist.x * w), int(wrist.y * h)
        a = int(t * 100) % 360
        draw_arc(frame, (wx, wy), 30, a, a + 120, C_BLUE, 2)
        draw_arc(frame, (wx, wy), 30, a + 180, a + 300, C_ORANGE, 2)
        cv2.putText(frame, "SCROLL", (wx - 25, wy - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_BLUE, 1, cv2.LINE_AA)

    elif gesture == "ALT_TAB":
        cv2.circle(frame, (ix, iy), 22, C_GOLD, 2, cv2.LINE_AA)
        a = int(t * 200) % 360
        for offset in [0, 90, 180, 270]:
            draw_arc(frame, (ix, iy), 30, a + offset, a + offset + 45, C_GOLD, 2)

    return frame


def add_to_startup():
    script_path = os.path.abspath(sys.argv[0])
    python_path = sys.executable
    cmd = f'"{python_path}" "{script_path}"'
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0, winreg.KEY_SET_VALUE
        )
        winreg.SetValueEx(key, "JARVIS_HandControl", 0, winreg.REG_SZ, cmd)
        winreg.CloseKey(key)
        print("[JARVIS] Başlangıca eklendi.")
    except Exception as e:
        print(f"[JARVIS] Başlangıca eklenemedi: {e}")

def remove_from_startup():
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0, winreg.KEY_SET_VALUE
        )
        winreg.DeleteValue(key, "JARVIS_HandControl")
        winreg.CloseKey(key)
        print("[JARVIS] Başlangıçtan kaldırıldı.")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[JARVIS] Başlangıçtan kaldırılamadı: {e}")


def main():
    global prev_x, prev_y, last_click_time, last_alt_tab_time, scroll_anchor_y
    global jarvis_listening, frame_count, hand_was_detected
    global voxels, pinch_active, pinch_timer_start
    global slouch_count, POSTURE_WARNED, last_bpm, bpm_timer

    load_user_data()
    add_to_startup()

    listen_thread = threading.Thread(target=listen_loop, daemon=True)
    listen_thread.start()

    rem_thread = threading.Thread(target=reminder_thread, daemon=True)
    rem_thread.start()

    cap = None
    for cam_index in [0, 1, 2]:
        print(f"Kamera {cam_index} deneniyor...")
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"Kamera {cam_index} bulundu!")
                break
            cap.release()
        cap = None

    if cap is None:
        print("UYARI: Kamera bulunamadi! Kamerasiz modda devam ediliyor...")
        jarvis_speak("Efendim, kamera bulunamadı. Kamerasız modda, sadece sesli komutlarla devam ediyorum.")
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    jarvis_speak("JARVIS sistemi aktif. Hizmetinizdeyim efendim. V tuşuna basarak benimle konuşabilirsiniz.")

    while True:
        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)
        else:
            # Kamera yoksa siyah bir ekran oluştur
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Sadece kamera varsa el ve vücut takibi yap
        results_hands = None
        results_pose = None
        if cap is not None:
            results_hands = hands.process(rgb)
            results_pose = pose.process(rgb)

        gesture_text = "---"

        # Duruş ve Nabız İşleme
        if results_pose and results_pose.pose_landmarks:
            landmarks = results_pose.pose_landmarks.landmark
            h, w, _ = frame.shape

            # 1. Nabız Ölçümü (Yüz bölgesinden rPPG simülasyonu)
            # Burun (Nose) landmarkı: 0
            nose = landmarks[0]
            nx, ny = int(nose.x * w), int(nose.y * h)
            
            # Yüzden bir ROI alalım (Burun çevresi)
            roi_size = 20
            if nx > roi_size and ny > roi_size and nx < w - roi_size and ny < h - roi_size:
                face_roi = frame[ny-roi_size:ny+roi_size, nx-roi_size:nx+roi_size]
                # Yeşil kanalın ortalaması (Hemoglobin yeşili soğurur)
                avg_green = np.mean(face_roi[:, :, 1])
                heart_rate_samples.append(avg_green)
                if len(heart_rate_samples) > 150: # ~5 saniyelik veri
                    heart_rate_samples.pop(0)
                
                # Basit BPM tahmini (sinyal değişim sıklığı)
                if len(heart_rate_samples) == 150 and time.time() - bpm_timer > 2:
                    # Sinyaldeki tepeleri say
                    diffs = np.diff(heart_rate_samples)
                    peaks = np.where((diffs[:-1] > 0) & (diffs[1:] < 0))[0]
                    if len(peaks) > 2:
                        calc_bpm = (len(peaks) / 5.0) * 60
                        if 50 < calc_bpm < 150:
                            last_bpm = calc_bpm
                    bpm_timer = time.time()

            # 2. Duruş Kontrolü (Omuz seviyesi)
            l_shoulder = landmarks[11]
            r_shoulder = landmarks[12]
            shoulder_y = (l_shoulder.y + r_shoulder.y) / 2
            
            if shoulder_y > 0.6: 
                slouch_count += 1
            else:
                slouch_count = max(0, slouch_count - 1)
            
            if slouch_count > 45: 
                if not POSTURE_WARNED:
                    jarvis_speak("Efendim, duruşunuz bozuluyor. Lütfen dik oturun.")
                    POSTURE_WARNED = True
                    slouch_count = -90
            else:
                if slouch_count < 0:
                    slouch_count += 1
                if slouch_count == 0:
                    POSTURE_WARNED = False

            mp_draw.draw_landmarks(frame, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_draw.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1),
                mp_draw.DrawingSpec(color=C_CYAN, thickness=1))

        if not jarvis_listening and hand_control_enabled:
            if results_hands and results_hands.multi_hand_landmarks:
                for hand_lm in results_hands.multi_hand_landmarks:
                    thumb_up, fingers_up = count_fingers(hand_lm)
                    index_tip = hand_lm.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    h, w, _ = frame.shape
                    ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                    iz = index_tip.z

                    if block_mode_active:
                        # Diğer el (bu el de olabilir) tamamen açıksa silme işlemi
                        if sum(fingers_up) == 4 and thumb_up: # 5 parmak açık
                            if len(voxels) > 0:
                                voxels = []
                                jarvis_speak("Tüm bloklar temizlendi.")

                        # Önizleme küpü
                        draw_cube(frame, (ix, iy, iz), size=42, color=C_BLOCK_CYAN, thickness=1)
                        
                        # Kıskacı (Pinch) kontrol et: Baş parmak ucu - İşaret parmağı ucu
                        thumb_tip = hand_lm.landmark[mp_hands.HandLandmark.THUMB_TIP]
                        tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
                        dist = math.sqrt((ix - tx)**2 + (iy - ty)**2)
                        
                        if dist < 30: # Pinch başladı
                            if not pinch_active:
                                pinch_active = True
                                pinch_timer_start = time.time()
                            
                            elapsed = time.time() - pinch_timer_start
                            
                            # Dolum halkası çiz (Loading Circle)
                            progress = min(elapsed / PINCH_HOLD_TIME, 1.0)
                            angle = int(progress * 360)
                            draw_arc(frame, (ix, iy), 35, -90, -90 + angle, C_BLOCK_CYAN, 3)
                            
                            if elapsed >= PINCH_HOLD_TIME:
                                # Üst üste gelmeyi engellemek için mesafe kontrolü
                                is_duplicate = False
                                for vxl in voxels:
                                    if math.sqrt((ix - vxl[0])**2 + (iy - vxl[1])**2) < 20:
                                        is_duplicate = True
                                        break
                                
                                if not is_duplicate:
                                    voxels.append((ix, iy, iz))
                                    jarvis_speak("Blok yerleştirildi.")
                                    # Zamanlayıcıyı sıfırla ki tekrar yerleştirmesin
                                    pinch_active = False
                                    pinch_timer_start = time.time() + 1.0 # 1 sn ara ver
                        else:
                            pinch_active = False

                    gesture = get_gesture(thumb_up, fingers_up)
                    gesture_text = gesture

                    frame = draw_hand_effects(frame, hand_lm, gesture)

                    if gesture == "MOVE":
                        raw_x = index_tip.x
                        raw_y = index_tip.y
                        margin = 0.1
                        raw_x = np.clip((raw_x - margin) / (1 - 2 * margin), 0, 1)
                        raw_y = np.clip((raw_y - margin) / (1 - 2 * margin), 0, 1)
                        target_x = int(raw_x * SCREEN_W)
                        target_y = int(raw_y * SCREEN_H)
                        prev_x = prev_x + (target_x - prev_x) / SMOOTHING
                        prev_y = prev_y + (target_y - prev_y) / SMOOTHING
                        pyautogui.moveTo(int(prev_x), int(prev_y))

                    elif gesture == "CLICK":
                        now = time.time()
                        if now - last_click_time > CLICK_COOLDOWN:
                            pyautogui.click()
                            last_click_time = now

                    elif gesture == "FIST":
                        now = time.time()
                        if now - last_click_time > CLICK_COOLDOWN:
                            pyautogui.rightClick()
                            last_click_time = now

                    elif gesture == "OPEN_HAND":
                        wrist_y = hand_lm.landmark[mp_hands.HandLandmark.WRIST].y
                        if scroll_anchor_y is None:
                            scroll_anchor_y = wrist_y
                        else:
                            delta = scroll_anchor_y - wrist_y
                            if abs(delta) > SCROLL_DEAD_ZONE:
                                scroll_amount = int(delta * SCROLL_SPEED)
                                pyautogui.scroll(scroll_amount)

                    elif gesture == "ALT_TAB":
                        now = time.time()
                        if now - last_alt_tab_time > ALT_TAB_COOLDOWN:
                            pyautogui.hotkey("alt", "tab")
                            last_alt_tab_time = now

                    if gesture != "OPEN_HAND":
                        scroll_anchor_y = None

                # 4. Özellik: Ekran Görüntüsü Hareketi (İki el ile çerçeve)
                if len(results_hands.multi_hand_landmarks) == 2:
                    h1 = results_hands.multi_hand_landmarks[0]
                    h2 = results_hands.multi_hand_landmarks[1]
                    t_up1, f_up1 = count_fingers(h1)
                    t_up2, f_up2 = count_fingers(h2)
                    
                    # Eğer iki elde de sadece işaret parmağı ve baş parmak açıksa (Çerçeve/L şekli)
                    if f_up1[0] and t_up1 and not any(f_up1[1:]) and \
                       f_up2[0] and t_up2 and not any(f_up2[1:]):
                        now = time.time()
                        if not hasattr(main, "last_ss_time"): main.last_ss_time = 0
                        if now - main.last_ss_time > 3.0: # 3 saniye cooldown
                            take_screenshot()
                            main.last_ss_time = now

        # Tüm yerleştirilen blokları çiz (el olmasa da ekranda kalsınlar)
        for vxl in voxels:
            draw_cube(frame, vxl, size=40, color=C_BLOCK_CYAN, thickness=2)

        frame = draw_hud(frame, gesture_text)

        cv2.imshow("J.A.R.V.I.S", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            jarvis_speak("Sistem kapatılıyor. Görüşürüz efendim.")
            break
        elif key == ord("v") or key == ord("V"):
            if not jarvis_listening:
                jarvis_listening = True
                jarvis_status = "DINLIYOR"
                print("[JARVIS] Dinleniyor... (V tuşu)")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()