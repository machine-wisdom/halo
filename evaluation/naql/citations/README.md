# Naql evaluation citations

## Public live evaluation

The public evaluator can prepare the citation inputs without signing in. It downloads the pinned QUL development snapshot (202 MB) and clones the pinned Leeds–King Saud Hadith Corpus. Install Git and curl. To prepare the files ahead of time, run this command from the repository root with a new output directory. [QUL project setup](https://qul.tarteel.ai/docs/project-setup) · [LK Hadith Corpus](https://github.com/ShathaTm/LK-Hadith-Corpus)

```sh
python3 evaluation/naql/citations/prepare.py /path/to/new/citation-inputs
```

Pass the directory to live evaluation with `--source-index /path/to/new/citation-inputs`.

The matcher uses all 6,236 Simple Hafs ayahs and all 33,906 bilingual Hadith Matn rows. It includes one short bilingual quotation for Qur’an 37:181, translated by Fadel Soliman for Bridges Foundation. This is the only complete Qur’an verse returned to the model in the archived evaluation. Partial matches for other verses still identify the source and word bounds. A complete match for another verse keeps its citation and word bounds in the lookup receipt. The evaluator withholds the caption text for those words and continues the run. Live results report `quran_display_withheld_count`, the number of uncached lookup results that withheld display for this reason, including zero. The output digest for these inputs is `7cc47720926614b67a573eb2467730f63614ab19c2b25563c1ee7236706bce2a`. [QUL Uthmani edition](https://qul.tarteel.ai/resources/quran-script/uthmani-ayah-by-ayah) · [Fadel Soliman’s Bridges translation](https://qul.tarteel.ai/resources/translation/fadel-soliman-bridges-translation)

Replaying the archived model replies produced the same lookup results and model messages across all 2,538 archived sections with either source mode. This check reuses saved replies. A fresh live run can match additional complete verses. Use the full historical index to display their published bilingual text.

## Build the full historical index

The complete index supplies the original published Arabic and English text for every Qur’an verse. QUL requires a free account to download the two original archives. Obtain the edition files under their publishers’ terms and keep the resulting index local. [QUL Uthmani ayah JSON 147](https://qul.tarteel.ai/resources/quran-script/uthmani-ayah-by-ayah) · [QUL Bridges simple JSON 411, version 1729166969](https://qul.tarteel.ai/resources/translation/fadel-soliman-bridges-translation)

Use Python with SQLite 3.54.1. Verify the library with `python3 -c "import sqlite3; print(sqlite3.sqlite_version)"`. Reuse the citation inputs directory from the previous section. Set `UTHMANI_ZIP` and `BRIDGES_ZIP` to the two QUL downloads, `CITATIONS` to the public citation inputs directory, and `INDEX` to a new output directory.

```sh
python3 evaluation/naql/citations/build_index.py \
  --uthmani "$UTHMANI_ZIP" --translation "$BRIDGES_ZIP" \
  --hafs "$CITATIONS/hafs.txt" --lk "$CITATIONS/lk" "$INDEX"
```

Pass `--source-index "$INDEX/sources.sqlite"` to live evaluation. The expected SHA-256 of `sources.sqlite` is `5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7`.
