import json
import requests
from bs4 import BeautifulSoup

URL = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="

headers = {"User-Agent": "Mozilla/5.0"}
resp = requests.get(URL, headers=headers, timeout=20)
resp.raise_for_status()

soup = BeautifulSoup(resp.text, "html.parser")

schemes = []
for row in soup.select("table tr"):
    cols = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
    links = [a.get("href") for a in row.find_all("a", href=True)]
    if len(cols) >= 2:
        schemes.append({
            "columns": cols,
            "links": links,
        })

fallback_text = "\n".join(
    line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
)

output = {
    "source_url": URL,
    "table_rows": schemes,
    "fallback_text": fallback_text[:15000],
}

with open("schemes_raw.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"Saved {len(schemes)} table rows to schemes_raw.json")
