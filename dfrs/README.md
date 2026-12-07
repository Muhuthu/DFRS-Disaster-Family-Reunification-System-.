# DFRS — Disaster Family Reunification System

A Flask + MySQL web app that helps reunite families separated by a
disaster. Families report missing relatives; response agents register
people found at shelters and hospitals; the system suggests matches
using **facial recognition** and **DNA (STR) comparison**, and an agent
confirms every identification before a reunification case moves on.

## Setup (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps face_recognition

copy .env.example .env        &:: then edit .env (SECRET_KEY, DB settings)

python generate_str_dataset.py  &:: only if data\ is empty
python import_dna_csv.py        &:: loads the DNA reference population
python build_face_index.py      &:: encodes faces in existing photos (optional)
python app.py
```

Tables are created automatically on start. Upgrading an existing
database adds two new tables (`face_encodings`, `dna_reference_profiles`)
and changes none of the existing ones. The old `dna_reference_samples`
table is no longer used and can be dropped.

## Roles

| Role | Can do |
|---|---|
| Family member (self-registers) | Report missing person (≤6 photos), view own reports, track case, notifications |
| Disaster response agent | Register found persons, face & DNA matching, identification review, reunification cases |
| Administrator | Disaster events, agencies, users |

Agent and admin accounts are created directly in the `users` table
(`role` = `disaster_response_agent` or `administrator`).

## Workflow

1. Family reports a missing person → photos are encoded by the face model immediately; the user is warned about photos without a usable face.
2. Agent registers a found person (with photo).
3. **Facial matching** — compare a chosen pair, or use **Automatic Face Search** to rank everyone on the other list.
4. **DNA matching** — register STR profiles for both people and compare.
5. **Identification review** — agent sees face + DNA evidence and decides confirmed / rejected / further investigation.
6. **Reunification case** — pending → verification → approved → contacting family → reunited → closed. The family is notified at each key step.

## Face recognition model (`face_model.py`)

Pipeline: detection (dlib HOG, or CNN with `FACE_DETECTION_MODEL=cnn`,
auto-upsampling for small faces) → 68-point landmark alignment →
**ResNet-34 embedding** (pre-trained by dlib on ~3 million faces, 99.38%
on the LFW benchmark) → Euclidean distance between 128-d embeddings.

- Every photo of the missing person is compared with the found person's photo; the closest pair decides.
- EXIF rotation is corrected, large photos are downscaled, and the largest face is used when several are present.
- Embeddings are cached in `face_encodings`, so each photo is processed once.
- Distance bands: ≤0.40 strong, ≤0.50 probable, ≤0.60 possible, >0.60 unlikely.
- Confidence % is a logistic calibration of the distance (0.40 ≈ 86%, 0.60 ≈ 35%) instead of the old `(1 − d) × 100`.

The model is used pre-trained rather than trained from scratch: training
a face network needs millions of labelled faces and GPUs, and in
practice deployed systems reuse a validated embedding model and tune
thresholds for their own setting (as done here).

## DNA model (`dna_model.py`)

Profiles use the 15 standard autosomal STR loci + Amelogenin:

```
D8S1179:13,14; D21S11:29,30.2; D7S820:10,11; CSF1PO:10,12; D3S1358:15,16;
TH01:6,9.3; D13S317:11,12; D16S539:9,11; D2S1338:19,23; D19S433:13,14;
vWA:16,17; TPOX:8,8; D18S51:14,16; D5S818:11,12; FGA:22,24; AMEL:X,Y
```

Each comparison tests two hypotheses:

- **Same person** (sample from a personal item) — every locus identical. Strength = 1 / random match probability.
- **Parent / child** (sample from a relative) — every locus shares an allele (one mismatch allowed for mutation). Strength = combined parentage index.

Allele frequencies come from 1,000 synthetic reference profiles
(`data/str_reference_population.csv`), with the NRC-II 5/2N minimum.
Fewer than 8 compared loci → inconclusive.

`data/demo_cases.csv` holds **200 ready-made test cases** (1,068 profiles).
Each case has a missing person (name, gender, age, last-seen location,
disaster event) with three samples to register as *missing person DNA*
(M1 personal item, M2 mother, M3 father) and two to register as *found
person DNA* (F1 the same person, F2 an unrelated person). Every 5th case
adds F3, a partial 10-locus profile, and every 7th adds F4, a profile with
a one-locus typing error. `Expected_Result` says what each comparison
should show; all 1,068 were checked against the DNA model.

**Search DNA** compares a pasted profile with every registered record,
like a DNA index database.

All DNA data is synthetic. This is an academic prototype, not a
validated forensic tool.

## Security

- CSRF tokens on every POST form (Flask-WTF), including the logout beacon.
- Passwords hashed (Werkzeug); registration requires a valid email and 8+ character password.
- 30-minute inactivity timeout; logout when the tab is closed or hidden for 2 minutes. Navigating within the app (links **and** form submissions) no longer logs the user out.
- Photos are validated as real JPEG/PNG and served only to logged-in users.
- `FLASK_DEBUG` and `SESSION_COOKIE_SECURE` are set from `.env`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Routes, models, session handling |
| `face_model.py` | Face detection, embedding, matching |
| `dna_model.py` | STR parsing, comparison, statistics |
| `generate_str_dataset.py` | Builds the synthetic STR datasets |
| `import_dna_csv.py` | Loads the reference population into the DB |
| `build_face_index.py` | Pre-computes face embeddings for existing photos |
