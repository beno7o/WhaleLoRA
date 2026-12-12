# Data

## Sources

| Source | URL | License / terms | Size |
| --- | --- | --- | --- |
| Watkins Marine Mammal Sound Database ("all cuts"), Woods Hole Oceanographic Institution | official: https://whoicf2.whoi.edu/science/B/whalesounds/ (offline for maintenance since about late 2025); copy used: https://archive.org/details/watkins-marine-mammal-sound-database-full-cuts | WHOI: free for personal and academic, non-commercial use, with credit; no reposting on other sites | 6.69 GB zip, 15,248 WAV clips, 54 species folders |
| Pre-trained AST, `MIT/ast-finetuned-audioset-10-10-0.4593` | https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593 | BSD-3-Clause | 346 MB |
| Cleaned split CSVs and reference predictions | from my önlab project: https://github.com/beno7o/Deep-Learning-for-Generalizable-Cetacean-Bioacoustic-Monitoring | own work | 7 MB (committed) |

Credit: *Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution and the New Bedford
Whaling Museum.* The audio is used for academic work only and is **not** committed or redistributed:
`scripts/download_watkins.py` fetches it (MD5 `bff18425f99948492db44badf1468331`). Because the official site
is offline, the archive.org copy is the only public source; it is itself a repost, which WHOI's terms
do not allow, so this is noted here rather than hidden.

## What is in the repository

| Path | Content |
| --- | --- |
| `data/splits/{grouped,main,session}/{train,val,test}.csv` | one row per clip: `category` (species), `filename`, `path` (relative to `raw/`), `recording` (tape), `year`, `duration_sec`, `sample_rate`, ... (`session` split: also `session`) |
| `data/reference_onlab/preds_*.csv` | test predictions of the önlab EfficientNet-B0 and Perch 2.0 models on the same test clips, used only as labelled reference points |
| `samples/` | synthetic sample files (no Watkins audio), made by `scripts/make_samples.py` |
| `models/lora_grouped_s42/`, `models/frozen_grouped/` | trained weights (LoRA adapter 1.3 MB, probe 125 KB); they contain no audio |

No Watkins audio is committed, because the WHOI terms forbid reposting. The tests and `samples/` use
synthetic audio instead, and the split CSVs show exactly which clips are used.

## Preparation

**1. Cleaning (done in the önlab project, `src/preprocess/clean.py` there).** The 2025 version of this
dataset that I used before had leakage and label problems, so the download was audited and cleaned:

| Rule | Clips removed |
| --- | --- |
| label in the download differs from the 2025 label (mostly White-beaked vs White-sided dolphin) | 535 |
| clip contains two species | 299 |
| shorter than 0.2 s | 272 |
| species with only 1–7 clips (not among the 44) | 31 |
| byte-identical duplicate | 13 |
| listed in the 2025 labels, but no audio file in the download (not among the 15,248) | 1 |

Result: 15,248 − 1,150 = **14,098 clean clips, 44 species, 378 recordings (tapes)**. Sample rates vary from under 4 kHz
(670 clips) to over 96 kHz (1,874 clips); they are kept and flagged.

**2. Splits.** Clips cut from the same tape share animals, hydrophone, boat noise and sample rate, so a
random clip-level split lets a model recognise *the recording* instead of *the species*. Three splits:

| Split | Species | Rule | Train / val / test clips | Role here |
| --- | --- | --- | --- | --- |
| **grouped** | 34 | each tape entirely in train, val or test; species need ≥ 3 tapes | 9,502 / 2,102 / 2,057 | **main evaluation** |
| main | 44 | random, stratified 70 / 15 / 15 by clip | 9,868 / 2,115 / 2,115 | "seen recordings" contrast |
| session | 26 | like grouped, but neighbouring tapes of the same year and species joined into one session | 8,402 / 2,159 / 1,744 | strictest check |

The test sets are used once, for the final numbers. The two choices made from data (the epoch and the
logistic regression C) are made on validation; all other settings were fixed in advance.

**3. Model input (`src/data.py`, `src/audio.py`).** For each clip: the first 5.12 s (88 % of clips are
no longer than that anyway), mixed to mono, resampled to 16 kHz with a polyphase filter, then AST's
128-bin log-mel filterbank (25 ms window, 10 ms hop, 512 frames, zero-padded) normalised with AudioSet's
mean and standard deviation. All features are cached once as float16 (`cache/features/`, about 1.8 GB).

## Known data issues and how they are handled

| Issue | Handling |
| --- | --- |
| Leakage between clips of one recording | grouped split as the main test; main split reported only as a contrast |
| Class imbalance (22 to 2,644 clips per species in the grouped split) | balanced class weights in the loss and the probe; macro-F1 as the main metric |
| Small, noisy val / test sets (often one recording per species) | 3 training seeds; 95 % intervals from resampling whole test recordings; paired differences |
| AST hears only 0–8 kHz (16 kHz audio) | measured: accuracy by share of the clip's power above 8 kHz (EVALUATION.md) |
| Curated clips: always one animal, no empty or noisy recordings | stated as a limitation; the app warns when the top probability is low |
| Possible label noise (White-beaked / White-sided dolphin) | conflicting clips removed; cannot be verified while WHOI is offline |
| One clip silent in its first 5.12 s (`SpermWhale/1962/62031002.wav`, sound starts at 7.1 s) | the feature cache marks it unusable (`ok` column); it is in the training sets only and is left out there, with a log message. A test clip without features would stop the evaluation. |
| Sample rate as a shortcut (e.g. the only gray whale training tape is 640 Hz–2 kHz) | sample rates are not equalised. Tested for the gray whale (`scripts/check_band_limit.py`, failure case 4 in EVALUATION.md): cutting whale clips to that band does not make the model say gray whale, so this shortcut was not confirmed |
