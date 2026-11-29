# T0036 frozen 8/4/4 source registry

2026-11-29 | **Frozen selection; acquisition authorized; no training or test evaluation**

This registry freezes 16 author-disjoint bilingual prose families: 4 EN + 4 PL train, 2 EN + 2 PL validation, 2 EN + 2 PL test. It replaces the T0034 candidate set's Prus train/test overlap by dropping Faraon and using two Kraszewski test works. Historical T0016 evidence is unchanged.

## Balance and authors

| Split | EN | PL | Authors |
|---|---:|---:|---|
| train | 4 | 4 | Arthur Conan Doyle, Bolesław Prus, Eliza Orzeszkowa, H. G. Wells, Jane Austen, Mary Shelley, Stefan Żeromski, Władysław Reymont |
| validation | 2 | 2 | Charlotte Brontë, Henryk Sienkiewicz, Lewis Carroll |
| test | 2 | 2 | Herman Melville, Józef Ignacy Kraszewski, Nathaniel Hawthorne |

Cross-split author overlap: **none**.

## Frozen families

| Candidate | Lang/split | Work | Author | Provider | Revision/freeze | Parts |
|---|---|---|---|---|---|---:|
| `en-train-pride-and-prejudice` | en/train | Pride and Prejudice | Jane Austen | Standard Ebooks | `git:a77a2dbbc0d11a17d6c68c581f17e26a65bd8168` | 61 |
| `en-train-frankenstein` | en/train | Frankenstein | Mary Shelley | Standard Ebooks | `git:abfa474c5e1df00ae8458ed8495b83e7f8b795cc` | 28 |
| `en-train-sherlock-holmes` | en/train | The Adventures of Sherlock Holmes | Arthur Conan Doyle | Standard Ebooks | `git:6c94b03802c2fb2059b7f1521665a601d640f77e` | 12 |
| `en-train-time-machine` | en/train | The Time Machine | H. G. Wells | Standard Ebooks | `git:fbd98543d4195ffdd8dbb90facb4309223bcb147` | 13 |
| `en-validation-alices-adventures` | en/validation | Alice's Adventures in Wonderland | Lewis Carroll | Standard Ebooks | `git:9e5eb58995d9fd2f609363d14786d8b0166bbbb9` | 12 |
| `en-validation-jane-eyre` | en/validation | Jane Eyre | Charlotte Brontë | Standard Ebooks | `git:c8f2dba4ad7fae8315289c1dd5594ae7a537ab31` | 38 |
| `en-test-moby-dick` | en/test | Moby Dick | Herman Melville | Standard Ebooks | `git:89725132954ec3f297e0d86f4a5ab636675d7f13` | 138 |
| `en-test-scarlet-letter` | en/test | The Scarlet Letter | Nathaniel Hawthorne | Standard Ebooks | `git:aec0955398a21776c3553e76a5ee3f95d2ca4224` | 24 |
| `pl-train-lalka` | pl/train | Lalka | Bolesław Prus | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 2 |
| `pl-train-chlopi` | pl/train | Chłopi | Władysław Reymont | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 4 |
| `pl-train-ludzie-bezdomni` | pl/train | Ludzie bezdomni | Stefan Żeromski | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 2 |
| `pl-train-nad-niemnem` | pl/train | Nad Niemnem | Eliza Orzeszkowa | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 3 |
| `pl-validation-quo-vadis` | pl/validation | Quo vadis | Henryk Sienkiewicz | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 1 |
| `pl-validation-rodzina-polanieckich` | pl/validation | Rodzina Połanieckich | Henryk Sienkiewicz | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 1 |
| `pl-test-stara-basn` | pl/test | Stara baśń | Józef Ignacy Kraszewski | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 3 |
| `pl-test-chata-za-wsia` | pl/test | Chata za wsią | Józef Ignacy Kraszewski | Wolne Lektury | `local-sha256:recorded-in-acquisition` | 1 |

## Rights and extraction

- **Standard Ebooks:** CC0 1.0 production; underlying public domain; U.S. public-domain warning. US/EU assessment only, not legal advice.
- **Wolne Lektury:** public-domain text; annotations/motifs separately licensed (CC BY-SA 4.0 observed; LAL 1.3 also referenced) and excluded. EU/Polish/US assessment only, not legal advice.
- Standard Ebooks: only pinned main-text XHTML parts in `selected_parts`; exclude titlepage, imprint, colophon, uncopyright, endnotes, introductions/prefaces, editorial notes, illustrations and metadata.
- Wolne Lektury: only official XML volume files in `selected_parts`; select `akap`, `akap_dialog`, `naglowek_rozdzial`, `dlugi_cytat`; exclude annotations, verse, illustrations, audio and metadata.
- Normalization: NFC, whitespace collapse, paragraphs joined by two LF.
- Dedup: exact SHA-256 and normalized paragraph dedup; 13-word-gram cross-split overlap audit with 0.1% investigation threshold.

## Caps

T512; V<=16,384; train <=1,000,000 valid (aim <=800k content), validation/test <=50,000 each; total <=1,100,000 valid; <=1,600,000 positions; <=128 MiB generated; <=4 MiB per raw/content source; <=32 sources; <=20,000 documents. No cap relaxation.

Acquisition status: **pending**. Observed hashes, retrieval times and extracted counts are recorded separately after download.
