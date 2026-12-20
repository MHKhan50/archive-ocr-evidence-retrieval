# Archive OCR Evidence Retrieval

[![CI](https://github.com/MHKhan50/archive-ocr-evidence-retrieval/actions/workflows/ci.yml/badge.svg)](https://github.com/MHKhan50/archive-ocr-evidence-retrieval/actions/workflows/ci.yml)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25136134.svg)](https://doi.org/10.5281/zenodo.25136134)

How much evidence does OCR noise hide when an agent or a researcher searches a digitised historical newspaper
archive? The main study (results below) measures this on 600 nineteenth-century British Library articles with OCR
and human transcriptions. The repository also holds the original provenance-aware agent pipeline for historical
carrier-pigeon events (package `pigeon_archive_agentbench`, command `pigeonbench`), which this study grew out of.

## Research objective

Can a multi-agent NLP pipeline extract structured historical communication events, retrieve source-linked evidence, and assess claims while preserving provenance and uncertainty?

This is historical-document analysis only, not a military operational tool.

## Agent architecture

1. **Research planner:** identifies query concepts, entities, and dates.
2. **Archive retrieval agent:** searches a curated local source corpus.
3. **Event extraction agent:** extracts candidate attributes using rule-assisted NLP.
4. **Claim verifier:** ranks passages using TF-IDF lexical retrieval.
5. **Provenance auditor:** checks source references for evidence and extracted events.
6. **Orchestrator:** coordinates agents and produces JSON output and an inspectable trace.

## Results: what OCR noise costs evidence retrieval in a newspaper archive

**Question.** The archive retrieval agent looks up passages for a claim in digitised text. In real archives that text
is machine OCR, not a clean transcription. How much evidence does the OCR hide, and from which kind of search?

**Data.** BLN600 (Booth, Thomas and Gaizauskas, LREC-COLING 2024): 600 nineteenth-century British Library newspaper
articles with Gale's OCR and a human transcription, aligned line by line (12,166 lines; line table from Thomas et al.,
EMNLP Findings 2026, downloaded at run time and not redistributed). Lines are grouped into 2,671 passages of five
lines, built once from the OCR and once from the transcription. Median passage character error rate (CER) is 4.0%
(quartiles 2.2%, 4.0%, 8.3%).

**Method.** 2,388 lookups (up to 4 per article), taken from the clean side: a *quote* (one transcribed line of at least
8 words) and *keywords* (the 4 rarest content words of that line). The task is to find the passage holding the line,
searching either the clean or the OCR passages. Retrievers: BM25, word TF-IDF, character 3-5-gram TF-IDF, a dense
encoder (all-MiniLM-L6-v2), and exact search (the phrase for quotes; all keywords present for keywords), the default
in many archive interfaces. 95% intervals from 1,000 resamples of articles. Code: `ocr_study/ocr_study.py`; Kaggle
notebook `notebooks/archive_ocr_retrieval_cpu.ipynb`; numbers in `ocr_study/results/summary.json`.

![Recall on clean vs OCR text, and by OCR quality](ocr_study/results/ocr_retrieval.png)

| Search | Quote, clean | Quote, OCR | Keywords, clean | Keywords, OCR | Keywords, OCR, worst CER quartile |
|---|---|---|---|---|---|
| Exact (found) | 100% | **15.2%** (13.6-16.9) | 100% | **50.3%** (47.8-52.7) | 22.1% |
| BM25, recall@1 | 98.8% | 95.7% (94.6-96.6) | 97.8% | 88.3% (86.8-89.8) | 71.2% |
| TF-IDF words | 97.0% | 91.2% | 95.2% | 82.0% | 60.0% |
| TF-IDF characters | 95.9% | 92.8% | 91.5% | 83.5% | 64.5% |
| Dense (MiniLM) | 66.9% | 54.0% | 34.3% | 24.7% | 18.3% |

**Findings.**

1. **Exact search hides most of the evidence.** A quoted line is found word for word in its own OCR passage only 15%
   of the time, and in the worst quarter of passages (CER above 8%) only 1%. Asking for all four keywords finds the
   passage half the time. An archive user, or an agent, that searches exactly and finds nothing has learned almost
   nothing about whether the evidence exists.
2. **Ranked lexical search absorbs most of the damage.** BM25 still puts the right passage first for 95.7% of quotes
   on OCR text (a drop of 3.1 points, 2.2-4.1), and 88% of keyword lookups. The loss is concentrated in the worst
   quarter of passages, where keyword recall falls to 71%.
3. **Character n-grams do not beat BM25.** They lose less than word TF-IDF (keywords: 8.0 vs 13.2 points), but BM25
   stays ahead on OCR text in every CER quartile.
4. **A small general-purpose dense encoder is the wrong tool here.** MiniLM finds the right passage first for only 67%
   of quotes even on clean text, and loses 12.9 points on OCR (11.1-14.7), four times the BM25 drop. Finding a
   passage from its own words, among many similar crime reports, is a lexical task.

**Limits.** One corpus: London crime reporting from one newspaper collection and one commercial OCR engine. Lookups
come from the documents themselves, so they are easier than real research questions, which paraphrase. Passages are
fixed five-line windows. The dense model is one small encoder, not tuned for historical English or retrieval at this
grain. The carrier-pigeon corpus in `data/` (six summaries) is not part of this study.

## Quick start

Python 3.9 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
pigeonbench --help
pigeonbench demo
```

## Main commands

```bash
pigeonbench verify --claim "British forces used carrier pigeons during the First World War."
pigeonbench extract
pigeonbench validate-annotations data/annotations/pilot_annotations.jsonl
```

The annotation validator checks structure, field values, unique event IDs, source identifiers, and evidence spans. JSON Schema Draft 2020-12 adds structural validation. The pilot file is intentionally empty: zero invalid records does not establish an annotated dataset or gold standard.

## Methods and research status

The baseline uses TF-IDF retrieval, word-level features and bigrams, rule-assisted event/date extraction, multi-agent orchestration, source-linked evidence, and provenance checks. Lexical similarity is not a probability of historical truth and does not independently prove a claim.

Planned comparisons include lexical versus semantic/hybrid retrieval, agentic versus non-agentic workflows, abstention, and efficiency. These require an independently annotated evaluation dataset. No expert-annotated gold standard or completed empirical evaluation is currently claimed.

## Data limitations and research integrity

The corpus contains six researcher-written summaries linked to institutional sources. It is small, not systematically sampled, and neither balanced nor comprehensive. Summaries are not substitutes for primary-source evidence. The project does not redistribute full source articles, archival scans, or photographs; public accessibility does not automatically grant reuse rights.

## Research documentation

- `docs/RESEARCH_PROTOCOL.md` — research questions, annotation, and evaluation.
- `docs/DATA_CARD.md` — dataset composition, intended use, and limitations.
- `docs/SOURCE_LICENSING_REGISTER.md` — provenance and rights-review status.
- `data/annotations/README.md` — annotation format and validation.
- `REFERENCES.md` — institutional references.

## Institutional references

- Australian War Memorial: https://www.awm.gov.au/articles/encyclopedia/pigeons-in-war
- National Army Museum: https://www.nam.ac.uk/explore/british-army-entrusted-its-secrets-birdbrains
- Library of Congress: https://guides.loc.gov/chronicling-america-war-pigeons
- Scottish Archives for Schools: https://www.scottisharchivesforschools.org/firstWorldWar/CarrierPigeons.asp
- Smithsonian National Museum of American History: https://americanhistory.si.edu/press/fact-sheets/cher-ami-fact-sheet-century-myth-and-public-memory
- U.S. Naval History and Heritage Command: https://www.history.navy.mil/browse-by-topic/exploration-and-innovation/navy-pigeons.html

## How to cite

```bibtex
@software{hussain2026archiveocr,
  author = {Hussain, Muzammal},
  title  = {{Archive OCR Evidence Retrieval: what OCR noise costs evidence search in a historical newspaper archive}},
  year   = {2026},
  version = {0.3.0},
  url    = {https://github.com/MHKhan50/archive-ocr-evidence-retrieval}
}
```

## Licence

MIT. See `LICENSE`.

## Development

```bash
make install   # dependencies
make test      # unit tests
make lint      # ruff lint and format check
make run       # pigeonbench --help
make docker    # build the image and run the CLI
```

Every push runs lint and tests on Python 3.10 and 3.12 (GitHub Actions).

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
