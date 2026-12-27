VISAGES = [
    "Pink Rathian",
    "Diablos",
    "Black Diablos",
    "Barroth",
    "Radiant Great Jagras",
    "Radiant Kulu-Ya-Ku",
    "Jyuratodus",
    "Tobi-Kadachi",
    "Paolumu",
    "Legiana",
    "Great Girros",
    "Radiant Rathian",
    "Radiant Odogaron",
    "Radiant Pink Rathian",
    "Rathian",
    "Rathalos",
    "Radiant Rathalos",
    "Radiant Diablos",
    "Radiant Barroth",
    "Anjanath",
    "Radiant Anjanath",
    "Pukei-Pukei",
    "Radiant Pukei-Pukei",
    "Kulu-Ya-Ku",
    "Radiant Paolumu",
    "Odogaron",
    "Radobaan",
    "Tzitzi-Ya-Ku",
    "Great Jagras",
    "Radiant Legiana",
    "Radiant Tobi-Kadachi",
    "Radiant Radobaan",
    "Radiant Tzitzi-Ya-Ku",
    "Radiant Great Girros",
    "Radiant Black Diablos",
    "Nergigante",
    "Kushala Daora",
    "Ruger Aidal",
    "Aptonoth",
    "Apceros",
    "Kelbi",
    "Hornetaur",
    "Vespoid",
    "Gajau",
    "Jagras",
    "Mernos",
    "Kestodon",
    "Raphinos",
    "Shamos",
    "Barnos",
    "Girros",
    "Gastodon",
    "Noios",
    "Warrior Atecoli",
    "Pitcher Atecoli",
    "Dodogama",
    "Lavasioth",
    "Zinogre",
    "Radiant Jyuratodus",
    "Radiant Gajau",
    "Radiant Hornetaur",
    "Radiant Vespoid",
    "Radiant Jagras",
    "Radiant Kestodon",
    "Radiant Mernos",
]

def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            ))
        prev = cur
    return prev[-1]


def _normalize(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def _strip_prefix(raw: str) -> str:
    low = raw.lower()
    idx = low.find("visage")
    if idx != -1:
        raw = raw[idx + len("visage"):]
        raw = raw.lstrip(": .\t\n")
    return raw.strip()


def match_visage(raw: str):
    if not raw:
        return None
    cleaned = _strip_prefix(raw)
    raw_norm = _normalize(cleaned)
    if not raw_norm:
        return None

    best_name = None
    best_dist = 10**9
    for name in VISAGES:
        name_norm = _normalize(name)
        if name_norm == raw_norm:
            return name
        dist = levenshtein(raw_norm, name_norm)
        if dist < best_dist:
            best_dist = dist
            best_name = name

    if best_name:
        max_allowed = max(2, len(_normalize(best_name)) // 3)
        if best_dist <= max_allowed:
            return best_name
    return None