"""T0089 attempt-002 authored synthetic bilingual prompt fixture.

All text below is authored for this task.  It contains no held corpus text,
no token arrays and no model output.  The fixture is tokenized locally with the
pinned BPE16k tokenizer; only source text, token counts and token digests are
recorded.  Repetition is deliberate for the repetition family and is bounded
before any timing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROMPTS = [
    {
        "id": "pl-prose",
        "language": "pl",
        "kind": "prose",
        "text": (
            "Biblioteka miejska otwierała się o siódmej rano. Pani Zofia "
            "ustawiała na parapecie doniczkę z rozmarynem i sprawdzała, czy "
            "wczorajsze książki wróciły na właściwe półki. Za oknem rzeka "
            "odbijała światło latarni, a tramwaj przejeżdżał z cichym "
            "szumem. Czytelnicy przychodzili po poradniki, powieści i mapy "
            "okolicznych lasów. Każdy miał swoje miejsce przy długim stole, "
            "swoją filiżankę i swoją historię. Kiedy zegar wybił południe, "
            "pani Zofia zapisała w notesie trzy nowe zamówienia i uśmiechnęła "
            "się do chłopca, który po raz pierwszy samodzielnie wybrał książkę."
        ),
    },
    {
        "id": "pl-factual",
        "language": "pl",
        "kind": "factual",
        "text": (
            "Wisła jest najdłuższą rzeką Polski. Jej źródła znajdują się w "
            "Beskidzie Śląskim, a ujście do Morza Bałtyckiego leży w pobliżu "
            "Gdańska. Rzeka przepływa przez Kraków, Warszawę, Płock i Toruń. "
            "W dorzeczu Wisły leży większość polskich miast oraz ważne obszary "
            "rolnicze. Zimą poziom wody zależy od topnienia śniegu i opadów, "
            "a latem od parowania i pracy zbiorników retencyjnych. Żegluga "
            "rzeczna wymaga regularnych pomiarów głębokości i konserwacji "
            "wałów przeciwpowodziowych. Naukowcy badają jakość wody, skład "
            "osadów i zmiany koryta rzeki, aby lepiej planować ochronę doliny."
        ),
    },
    {
        "id": "pl-structured",
        "language": "pl",
        "kind": "structured",
        "text": (
            "{\n"
            "  \"projekt\": \"zielona_pracownia\",\n"
            "  \"wersja\": 2,\n"
            "  \"kroki\": [\n"
            "    {\"krok\": 1, \"opis\": \"sprawdź listę materiałów\"},\n"
            "    {\"krok\": 2, \"opis\": \"zapisz pomiary temperatury\"},\n"
            "    {\"krok\": 3, \"opis\": \"porównaj wyniki z normą\"}\n"
            "  ],\n"
            "  \"uwagi\": \"każdy wpis wymaga daty i podpisu\"\n"
            "}"
        ),
    },
    {
        "id": "pl-repetition",
        "language": "pl",
        "kind": "repetition",
        "text": (
            "Rano sprawdzamy światło. W południe sprawdzamy cień. Wieczorem "
            "sprawdzamy temperaturę. Rano sprawdzamy światło. W południe "
            "sprawdzamy cień. Wieczorem sprawdzamy temperaturę. Każdy pomiar "
            "zapisujemy w zeszycie i porównujemy z poprzednim dniem."
        ),
    },
    {
        "id": "en-prose",
        "language": "en",
        "kind": "prose",
        "text": (
            "The workshop stood at the end of a narrow lane, behind a wall "
            "of climbing roses. Every morning the carpenter opened the double "
            "doors and swept sawdust into a neat pile. She sorted chisels by "
            "length, checked the grain of each board, and wrote the day's "
            "orders on a chalkboard. Customers came for repaired chairs, "
            "small tables, and boxes with brass hinges. Some stayed to watch "
            "the plane curl a thin ribbon of wood from an edge. At noon the "
            "kettle whistled, and the lane filled with the smell of tea and "
            "fresh shavings."
        ),
    },
    {
        "id": "en-factual",
        "language": "en",
        "kind": "factual",
        "text": (
            "Photosynthesis converts light energy into chemical energy. "
            "Chloroplasts in plant cells contain chlorophyll, which absorbs "
            "mostly red and blue light. Water enters through the roots and "
            "travels to the leaves, while carbon dioxide enters through small "
            "pores called stomata. The light reactions produce ATP and "
            "NADPH, and the Calvin cycle uses them to build sugars. Oxygen is "
            "released as a by-product. The rate of photosynthesis depends on "
            "light intensity, temperature, water availability and carbon "
            "dioxide concentration. Farmers and ecologists measure these "
            "factors to understand crop growth and carbon exchange."
        ),
    },
    {
        "id": "en-structured",
        "language": "en",
        "kind": "structured",
        "text": (
            "def summarize(values):\n"
            "    \"\"\"Return count, minimum, maximum and mean.\"\"\"\n"
            "    if not values:\n"
            "        return {\"count\": 0}\n"
            "    total = sum(values)\n"
            "    return {\n"
            "        \"count\": len(values),\n"
            "        \"min\": min(values),\n"
            "        \"max\": max(values),\n"
            "        \"mean\": total / len(values),\n"
            "    }\n"
        ),
    },
    {
        "id": "en-repetition",
        "language": "en",
        "kind": "repetition",
        "text": (
            "We check the light in the morning. We check the shadow at noon. "
            "We check the temperature in the evening. We check the light in "
            "the morning. We check the shadow at noon. We check the "
            "temperature in the evening. Every reading goes into the notebook "
            "and is compared with the previous day."
        ),
    },
]


def tokenizer_digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(tokenizer_path, min_tokens=640):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    result = []
    for entry in PROMPTS:
        unit = entry["text"]
        text = unit
        index = 1
        while len(tokenizer.encode(text).ids) < min_tokens:
            text += f"\n\n[{entry['id']} {index}]\n\n" + unit
            index += 1
        encoded = tokenizer.encode(text)
        result.append({
            "id": entry["id"],
            "language": entry["language"],
            "kind": entry["kind"],
            "source": "authored synthetic T0089 fixture; no held corpus text",
            "token_count": len(encoded.ids),
            "token_sha256": hashlib.sha256(
                json.dumps(encoded.ids, separators=(",", ":")).encode()).hexdigest(),
        })
    return {
        "schema": "splot-t0089-synthetic-prompts-v1",
        "tokenizer_sha256": tokenizer_digest(tokenizer_path),
        "min_tokens": min_tokens,
        "prompts": result,
        "no_held_text": True,
        "no_token_ids_published": True,
    }


def token_ids(tokenizer_path, prompt_id):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for entry in PROMPTS:
        if entry["id"] != prompt_id:
            continue
        text = entry["text"]
        index = 1
        while len(tokenizer.encode(text).ids) < 640:
            text += f"\n\n[{entry['id']} {index}]\n\n" + entry["text"]
            index += 1
        return tokenizer.encode(text).ids
    raise KeyError(prompt_id)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    value = build(args.tokenizer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps(value, indent=2))
