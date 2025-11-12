import csv, re, requests
from bs4 import BeautifulSoup

API = "https://life-is-strange.fandom.com/api.php"
PAGE = "Episode_1:_Chrysalis_-_Script"

def get_sections():
    # Liste les sections (titres + index)
    r = requests.get(API, params={
        "action":"parse", "page": PAGE, "prop":"sections",
        "format":"json", "formatversion":"2"
    })
    r.raise_for_status()
    data = r.json()
    return [(s["index"], s["line"]) for s in data["parse"]["sections"]]

def get_section_html(index):
    r = requests.get(API, params={
        "action":"parse", "page": PAGE, "prop":"text", "section": index,
        "format":"json", "formatversion":"2"
    })
    r.raise_for_status()
    return r.json()["parse"]["text"]

def iter_text_blocks(html):
    soup = BeautifulSoup(html, "html.parser")
    # Les répliques sont majoritairement dans <p> avec "Max:" / "Chloe:" etc.
    for p in soup.select("p, li"):
        txt = p.get_text(" ", strip=True)
        if txt:
            yield txt

# Heuristiques pour extraire (SPEAKER: utterance)
SPEAKER_RE = re.compile(r"^([A-Z][A-Za-z'. -]{0,40}?):\s*(.+)$")

def parse_dialogue(txt):
    m = SPEAKER_RE.match(txt)
    if not m:
        return None
    speaker, utter = m.group(1).strip(), m.group(2).strip()
    # Nettoyage léger des didascalies entre [] ou (thinking)
    utter = re.sub(r"\[(.*?)\]", "", utter)  # enlève [bracketed stage directions]
    utter = re.sub(r"\((thinking|whisper|sighs|gasps|laughs|.*?)\)", "", utter, flags=re.I)
    utter = re.sub(r"\s{2,}", " ", utter).strip(" –-— ")
    return speaker, utter

def main(out_csv="data/dialogues_lis1.csv"):
    sections = get_sections()
    rows = []
    turn_id = 0
    for index, title in sections:
        # on ignore les sections non script si besoin
        if title.lower() in {"overview","summary","choices","image gallery"}:
            continue
        html = get_section_html(index)
        for block in iter_text_blocks(html):
            parsed = parse_dialogue(block)
            if parsed:
                speaker, text = parsed
                turn_id += 1
                rows.append({
                    "game":"LifeIsStrange",
                    "scene": title,
                    "turn_id": turn_id,
                    "speaker": speaker,
                    "text": text
                })

    # sauvegarde CSV
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["game","scene","turn_id","speaker","text"])
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
