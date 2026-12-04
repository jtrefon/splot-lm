# Kontrakt danych i tokenizera SPLOT v0.1
Projekt | 26.11.2026 | #8 | [EN — wersja referencyjna](README.md)

**Stan na 04.12.2026 (C0039):** T0087/005 207,47M technicznych celów, wykonywalny plan100M (40M PL/60M EN), maski NTP/A2, polskie STEM OpenAGH. Ograniczona kwalifikacja lokalnego train/dev, brak historycznych odcisków testu. Zamrozić plan /005 dla T0092; dalsze pozyskiwanie osobno, bez twierdzeń o licencjach wag. [Ocena](../evaluation/T0087-attempt-005-disposition.md).

Skrócona wersja polska. Docelowy pilotaż według rzeczywistych tokenów treści: 30% wysokiej jakości angielski, 30% polski, 20% kod, 10% matematyka/rozumowanie, 10% źródła referencyjne i techniczne. W dwóch ostatnich kategoriach cel 50:50 PL/EN, jeśli pozwolą jakość i prawa; docelowo ~40% PL, 40% EN, 20% kod. Porównanie proporcji EN/PL jako osobna ablacja. 100M tokenów po akceptacji danych, 1B późniejszy scenariusz, nie pobrano korpusu.

Rejestr źródeł zawiera FineWeb-Edu, FineWeb-2 (pol_Latn), Wikipedię PL/EN, Wolne Lektury, The Stack v2 i OpenWebMath jako kandydatów. Licencja bazy ODC-BY nie nadaje automatycznie praw do treści stron; warunki Common Crawl, zastrzeżenia TDM, prawa indywidualnych źródeł i prywatność wymagają przeglądu. Wikipedia: atrybucja/share-alike, wyjątki na poziomie strony. Wolne Lektury: prawa konkretnego utworu/wydania. Kod: wyłącznie zweryfikowane licencje, bez nieznanych, z atrybucją i opt-out. Nie zaakceptowano warunków źródeł bramkowanych ani nie pobrano danych. Oddzielnie oceniamy prawa do redystrybucji danych, tokenizera i wag (#11). Wersja rejestru nie jest wersją gotowego korpusu; brak identyfikatora rewizji i decyzji prawnej blokuje trening.

Przetwarzanie: zamrożenie źródeł i hashy, czyszczenie PII/sekretów, grupowanie rodzin dokumentów i transitive dedup przed podziałem, bliskie duplikaty (MinHash i potwierdzenie Jaccarda), odseparowanie benchmarków i ich tłumaczeń, zamrożony podział na train/validation/test, audyt per język/domena. Tokenizer trenujemy wyłącznie na train. Nie twierdzimy, że kontrola gwarantuje brak semantycznego wycieku. Długie dokumenty dzielimy jawnie w obrębie przypisanego splitu, zachowując rodzica; pozycje i stany resetowane na segment, NTP/MTP nie przekracza granic. Padding bez aktualizacji stanu.

Proponowany wspólny byte-level BPE 32768, bez stratnej normalizacji, pełny alfabet bajtowy, zachowanie znaków diakrytycznych, białych znaków i kodu. Porównanie 16K i 32K, próbka train równoważona początkowo bajtami (40% PL, 40% EN, 20% kod). Mierzymy tokeny/słowo, bajty/token, roundtrip, szybkość i bits per byte; progi pilotażu do zatwierdzenia. PAD=0, BOS=1, EOS=2, UNK=3, 4–7 rezerwa. Kontrolne tokeny wstawia packer, nie tekst użytkownika. Wersja biblioteki, próbka, pretokenizer i artefakt z hashami do utrwalenia.

Dołączony oracle syntetyczny: 80 własnych krótkich dokumentów, deterministyczny split, dokładny dedup i grupowanie, kodowanie UTF-8, maski offsetu 1/2. 6 testów przeszło. To nie BPE, nie rzeczywisty korpus, nie test generalizacji; szablony są podobne między splitami, brak implementacji dedup przybliżonego i decontamination. #9 może rozpocząć referencję z tym interfejsem. #8 pozostaje otwarte do faktycznej akwizycji, audytu, zamrożenia splitu i treningu/evaluacji tokenizera.

**Aktualizacja 2026-11-29:** T0017 zakończony z udokumentowanymi odstępstwami proceduralnymi; T0027/T0035 pilotaże porównawcze. [T0036](../evaluation/T0036-disposition.md) częściowo zaakceptowany: poprawa limitów producenta, prywatny korpus 16 rodzin, 746 695 tokenów treści treningowej; pochodzenie i adapter wymagają kwalifikacji T0038. Bez zgody na trening ani redystrybucję.

C0002: [T0038](../evaluation/T0038-disposition.md) odzyskane skrypty, raportowane hashe zgodne, 129 662 166 B plików prywatnych; syntetyczna kwalifikacja adaptera. Brak archiwum praw dla 16 pozycji blokuje rzeczywisty odczyt treningowy; T0040 oceni aktualne deklaracje z datą, bez przypisywania ich do przeszłości.

C0003: [T0040](../evaluation/T0040-disposition.md) 8/16 aktualnych deklaracji praw, adapter wzmocniony; polskie edycje pozostają zablokowane. [T0041](../evaluation/T0041-acceptance.md) syntetyczny CLI i walidacja zaakceptowane. T0016 to odrębny wcześniej dopuszczony pilotaż, bez przenoszenia oceny praw na T0036.

C0004: [T0042](../evaluation/T0042-disposition.md) zaakceptowana techniczna kwalifikacja odczytu: 758 880/40 458 etykiet NTP trening/walidacja, 94 bloki testowe wyłącznie audytowane. Ocena praw terytorialnych i współczesnych edycji wymaga korekty, bez treningu i transferu.

C0005: [strategia otwartych korpusów](open-corpus-strategy.md) — priorytet dla tekstów domeny publicznej Korpusu Dyskursu Parlamentarnego i dokumentów urzędowych; odrębna tożsamość zbioru i tokenizatora, atrybucja. T0036 zachowany, bez dopuszczenia treningu.

C0006: [T0044](../evaluation/T0044-disposition.md) próbka PPC V7211, 263/66/52 bloki, trening 131707 tokenów treści/131970 NTP, walidacja 33559/33625; test wyłącznie audyt. Zaakceptowana obserwacja uczenia MPS, odtwarzalny skrypt i rozszerzenie korpusu w T0046. Bez porównania NLL między korpusami.

C0007: [T0046](../evaluation/T0046-disposition.md) dokładne odtworzenie T0044; archiwum kadencji 1 500 327 515 B, 19 źródeł, 897910/33894/44589 tokenów treści, 2051/76/99 bloków, V16384, raportowane zerowe nakładanie 13-gramów. Trening z posiedzeń plenarnych, walidacja/test z komisji. Bez metryki testowej; niezależne odtworzenie na Linux w zmienionym T0047.

C0008: [T0047](../evaluation/T0047-disposition.md) niezależne odtworzenie PPC na Linux; bez przesyłania prywatnych artefaktów. [Program dwujęzyczny](bilingual-pretraining-blueprint.md): 12 domen, metadane języka i domeny, docelowy zasób 500M–1B, etapy 10M/100M/500M, porównanie tokenizerów i analiza ekspertów; T0049/T0050, zachowane limity pilot-v1.

## Przegląd C0009 — 2026-11-29
T0049 zgromadził 62,47 mln wstępnych tokenów treningowych; korpus i tokenizery pozostają w kwarantannie: niejednoznaczne licencje, nieutrwalone rewizje, niewystarczające grupowanie i deduplikacja, 8/12 dziedzin i ok. 4,04% polskich bajtów języka naturalnego. T0050 niezależnie zbudował mieszankę kwalifikacyjną v2 (5,19 mln tokenów treści, trzy dziedziny) i przeprowadził jedną parę treningów CUDA (1 996 938 etykiet każdy; BPB SPLOT/dense 1,859479/2,049411; 6719/35488 etykiet/s bez walidacji). Wynik opisowy, nie dowód przewagi jakościowo-kosztowej; brak zatwierdzenia korpusu/tokenizera lub architektury. Otwarte ograniczenia strumienia, kontraktu i tożsamości checkpointu. Kolejne T0051/#171 i T0052/#172; bez uruchomienia 10M.
