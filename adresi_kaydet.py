"""Panodaki Neon adresini .env dosyasina yazar. Sifreyi ekrana basmaz."""
import re
import subprocess
from pathlib import Path

raw = subprocess.run(["pbpaste"], capture_output=True, text=True).stdout
m = re.search(r"postgres(?:ql)?://[^\s'\"]+", raw)
if not m or "@" not in m.group(0) or "neon.tech" not in m.group(0):
    print("\n  HATA: Panoda Neon adresi bulunamadi.")
    print("  Neon'da yesil Connect butonuna bas, adresin yanindaki KOPYALA simgesine tikla,")
    print("  sonra adresi_kaydet.command dosyasina tekrar cift tikla.\n")
    raise SystemExit(1)

url = m.group(0)
pw = re.match(r"postgres(?:ql)?://[^:/@]+:([^@]*)@", url)
if not pw or set(pw.group(1)) <= set("*•"):
    print("\n  HATA: Kopyalanan adreste sifre gizli (yildizli) gorunuyor.")
    print("  Connect penceresinde 'Show password' / goz simgesine bas, sonra tekrar kopyala.\n")
    raise SystemExit(1)

Path(__file__).with_name(".env").write_text(f"DATABASE_URL={url}\nDATA_ROOT=~/proje13-data\n")
host = url.split("@", 1)[1].split("/", 1)[0]
print("\n  TAMAM: Adres .env dosyasina kaydedildi.")
print(f"  Sunucu: {host}\n  Bu pencereyi kapatabilirsin.\n")
