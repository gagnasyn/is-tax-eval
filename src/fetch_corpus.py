from pathlib import Path
import requests
from bs4 import BeautifulSoup

URLS = {
    "helstu_tolur_2026.txt": "https://www.skatturinn.is/einstaklingar/helstutolur/2026/",
    "skattthrep_2026.txt": "https://www.skatturinn.is/einstaklingar/stadgreidsla/skattthrep/2026/",
}

out_dir = Path("data/raw")
out_dir.mkdir(parents=True, exist_ok=True)

for filename, url in URLS.items():
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    # Strip nav/scripts and save raw readable text
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    (out_dir / filename).write_text(text, encoding="utf-8")
    print(f"Saved {filename} ({len(text)} chars)")
