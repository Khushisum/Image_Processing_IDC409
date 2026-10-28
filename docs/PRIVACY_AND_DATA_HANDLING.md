# Privacy and data-handling rules

## What data this project uses
Only **publicly available, openly licensed data**:
- LFW face photos (research dataset, fetched with scikit-learn)
- Wikimedia Commons images with CC or public-domain licences
- Mixkit stock videos (free licence)

**No real student photos or videos are collected, used or uploaded.** Every file used is logged in `docs/data_sources.csv` (source, URL, licence, author, date).

## Rules we follow (these apply to public data too)
1. **Licence and terms:** data is used for coursework and research only; it is never redistributed.
2. **Nothing personal in GitHub:** `data/` (photos, videos, models, embeddings) is in `.gitignore`. Notebook outputs are cleared before every commit so no face appears in a saved output.
3. **No re-identification:** we do not try to find out who unnamed people in a dataset are, and we do not scrape YouTube or social media.
4. **Embeddings are biometric data:** treated like photos. They stay local and are never committed.
5. **Local processing only:** no cloud upload, no online face-recognition services.
6. **Separate public and real data:** if real class data is ever added, it lives in a different folder and never mixes with public data.
7. **Provenance:** a file without a row in `docs/data_sources.csv` is not used.

## If this is ever used with real students
This prototype is **not** cleared for that. A real deployment would first need: written, informed consent per student; the right to withdraw and have data deleted; a retention limit (for example, deleted at the end of the semester); access restricted to the teacher; a manual-verification path for every Unknown or disputed result; and approval from the institution.
