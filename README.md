<div align="center">

# 🔎 Saakshi — Vehicle Evidence Checker

### *"Don't trust a photo. Trust evidence that agrees with itself."*

`Python 3.11` &nbsp;·&nbsp; `53 Tests Passed` &nbsp;·&nbsp; `YOLOv8n ONNX · 99.7% mAP@50` &nbsp;·&nbsp; `0 Schema Errors` &nbsp;·&nbsp; `PII Masked` &nbsp;·&nbsp; `Offline CPU` &nbsp;·&nbsp; **[▶ Watch Demo Video](assets/Saakshi.mp4)**

<br/>

<img src="assets/Screenshot%202026-12-27%20222003.png" alt="Saakshi Step 1 — Add Inspection Photos Dashboard" width="100%"/>

<sub><b>Step 1 — Inspection Intake Dashboard:</b> Wide responsive layout, live KPI cards, synthetic demo cases, upload cards with blur/glare tips, and zero external fonts, images, or scripts.</sub>

</div>

---

## 💡 What Is Saakshi?

**Saakshi** (*"witness"*) helps Indian used-vehicle buyers, small lenders, and insurers verify whether a vehicle's photos and papers agree with each other from a phone or desktop browser.

Instead of blindly trusting one photo or letting a user game the score, Saakshi treats every input — **number plate, RC document, registry record, odometer, and capture metadata** — as a witness:

1. **Extract with provenance:** Every reading keeps `{value, confidence, source_image, crop_box}`.
2. **Cross-examine claims:** Checks plate vs RC vs registry, last-4 chassis/engine suffixes, green EV plate vs fuel type, expired documents, blacklist/RC status, hypothecation, duplicate/reused photos (`dHash`), and odometer plausibility for vehicle age.
3. **Refuse to guess & ask for one more proof:** If a key witness is missing, blurry, or contradicted, Saakshi **never** returns `"Consistent"`. It labels incomplete scores **PROVISIONAL** and requests **one targeted photo with a fresh random 6-character code** *(honestly noting this makes cheating harder, not impossible)*.

---

## 🖼️ Dashboard Tour (100% Synthetic Demo Data — Zero Real PII)

### Step 3 — All Three Verdict States

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/Screenshot%202026-12-27%20222222.png" alt="Clean case — Consistent 100/100" width="100%"/>
      <br/><b>✅ Consistent — 100 / 100</b><br/>
      <sub><code>KA05MN1234</code> · All witnesses agree, green crop highlights &amp; Witness Matrix.</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/Screenshot%202026-12-27%20222233.png" alt="Mismatch case — Contradiction found 14/100" width="100%"/>
      <br/><b>⚠️ Contradiction Found — 14 / 100</b><br/>
      <sub><code>MH12DE1433</code> · Engine suffix differs, reused photo, expired insurance &amp; challenge <code>CODE: 21BE43</code>.</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/Screenshot%202026-12-27%20222252.png" alt="Unclear photo — Not enough evidence 80/100 provisional" width="100%"/>
      <br/><b>❓ Not Enough Evidence — 80 / 100</b><br/>
      <sub><code>TN09CD5678</code> · Blurry odometer marked <b>PROVISIONAL</b>, <code>Engine: (not readable)</code> &amp; <code>CODE: F488E7</code>.</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>👀 Expand Step 2 Screenshots — Masked Review Details (Owner, Chassis &amp; Engine Locked Read-Only)</b></summary>
<br/>
<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/Screenshot%202026-12-27%20222143.png" alt="Step 2 — Clean case masked details" width="100%"/>
      <br/><b>Clean Case (<code>KA05MN1234</code>)</b><br/>
      <sub><code>9/9</code> fields read · <code>94%</code> avg conf · Owner/Chassis/Engine masked &amp; disabled.</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/Screenshot%202026-12-27%20222155.png" alt="Step 2 — Mismatch case masked details" width="100%"/>
      <br/><b>Mismatch Case (<code>MH12DE1433</code>)</b><br/>
      <sub><code>9/9</code> fields read · <code>92%</code> avg conf · Edits never erase penalties or boost score.</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/Screenshot%202026-12-27%20222206.png" alt="Step 2 — Unclear photo blur warning" width="100%"/>
      <br/><b>Unclear Photo (<code>TN09CD5678</code>)</b><br/>
      <sub>Inline blur tip · <code>3/9</code> read · <code>6</code> clearly tagged <b>Missing</b> (never <code>"UNKNOWN"</code>).</sub>
    </td>
  </tr>
</table>
</details>

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Number plate photo<br/>(ANPR: YOLOv8n ONNX + OCR)"] --> E["Claim Cross-Examiner<br/>saakshi/verifier.py"]
    B["RC document photo<br/>(Doc AI: RapidOCR + Layout)"] --> E
    C["RC Details API<br/>(Mock / .env HTTP)"] --> E
    D["Odometer &amp; metadata<br/>(Overlays + dHash)"] --> E
    E --> F{"Enough evidence?<br/>Hard abstention rule"}
    F -->|"Yes (all key inputs clear)"| G["Evidence Passport<br/>Consistent / Contradiction found<br/>(masked JSON + crops)"]
    F -->|"No (missing/unclear/screenshot)"| H["Next-Photo Request<br/>1 targeted shot + 6-char code"]
    H -->|"new photo re-enters"| D
```

---

## 🚀 Quick Start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Task | Command |
|---|---|
| **Launch dashboard UI** (offline ready) | `.\.venv\Scripts\streamlit.exe run app.py` |
| **One-command batch inference** (JSON) | `.\.venv\Scripts\python.exe -m saakshi.predict --input-dir "<path-to-rc-images>" --out outputs/predictions.json` |
| **Validate output JSON schema** | `.\.venv\Scripts\python.exe -m saakshi.evaluate --pred outputs/predictions.json --check-schema` |
| **Run mock FastAPI RC Details API** | `.\.venv\Scripts\python.exe -m uvicorn saakshi.mock_api:app --port 8000` |
| **Run all unit & regression tests** | `.\.venv\Scripts\python.exe -m pytest -q` |
| **Hand-label val rows locally** *(offline only)* | `.\.venv\Scripts\streamlit.exe run tools/label_helper.py` |
| **Score filled validation CSVs** | `.\.venv\Scripts\python.exe -m saakshi.score_labels --run-rc --run-odo` |

> **API swapping:** Copy `.env.example` to `.env` to switch from `mock` mode to an authorised provider (`SAAKSHI_RC_API_MODE=http`, `SAAKSHI_RC_API_URL`, `SAAKSHI_RC_API_KEY`). **Never commit `.env` or scrape government portals.**

---

## 📊 Verified Results (No Invented Metrics)

### Indian ANPR (Real Held-Out Test Split + Synthetic)
*Real-plate metrics use the public `witvix/indian-truck-license-plates-sample` dataset (`CC-BY-NC-4.0`, SHA-256 deduplicated split).*

| Benchmark | Split | Key Results | Median CPU |
|---|---|---|---:|
| **YOLOv8n Detection** | `n=70` unseen real photos (`87` plates) | P **`97.6%`** · R **`97.7%`** · **`mAP@50: 99.7%`** · **`mAP@50-95: 89.5%`** | — |
| **Real E2E OCR** *(baseline → ONNX)* | `n=25` held-out real photos | IoU≥0.5 `68.0%→`**`88.0%`** · Grammar `92.0%→`**`96.0%`** · Exact `80.0%→`**`88.0%`** · Char `89.4%→`**`94.3%`** | `7,053→`**`2,307 ms`** (`3.1×` faster) |
| **Synthetic 7-Type Plates** | `n=70` (std, BH, 2-line, HSRP, EV, yellow, black) | Exact **`100%`** · Char **`100%`** · IoU@0.5 **`84.3%`** | **`446 ms`** |

### RC Extraction, Odometer Overlays & Hold-Out Set (`1,799` Private Field Images)
*Dataset audit: `0` corrupt, `101` exact SHA-256 duplicate groups (`105` extra copies, `0` leak into `RCTest`), **`86%` (`1,547/1,799`) missing EXIF** (`0/118` EXIF GPS in `odo_rpm/`).*

| Module | Split | Measured Output *(clearly distinguished from P/R/F1)* | Median CPU |
|---|---|---|---:|
| **RC Doc AI** *(fill rates)* | `n=30` stratified `val` (`14` States) | `rc_number` **`93.3%`** · `engine` **`80.0%`** · `reg_date` **`76.7%`** · `maker`/`fuel` **`73.3%`** · `chassis`/`owner` **`70.0%`** · `address`/`class` **`66.7%`** · `validity` **`60.0%`** | **`2,796 ms`** |
| **Odometer & Overlays** | `n=25` real `odo_val` | Overlay TS **`92.0%`** (`4→92%`) · Overlay GPS **`88.0%`** (vs `0%` EXIF) · Odo read **`80.0%`** | `8,343 ms` |
| **Mis-File Detection** | `n=25` `odo_val` vs weak proxy | `TP=1, FP=2, FN=2, TN=20` *(missed `bonnet` & `damage`)* | — |
| **Hold-Out `RCTest`** | `n=46` (`schema_ok: true`) | `0` schema errors · `reg_date` **`97.8%`** · `engine`/`addr` **`91.3%`** · `rc_number` **`89.1%`** · `owner_name` **`8.7%`** *(pre-hardening)* · `plate`/`odo`/`trust_score` = `null` | `17,107 ms` |
| **Robustness Hardening** | 7 RC + 4 ANPR perturbations | RC `rc_ok` **`7/7`** · `owner_name` **`0/7 → 7/7`** · ANPR **`4/4`** | Rotated **`1.6×–5.8×` faster** |

### Quality & Browser Verification
- **Unit & regression tests:** **`53 passed`** (`pytest -q`, 0 warnings) — covers plate grammar, RC parsing, overlays, schema validation, anti-cheat edit scoring, Step 2 masking, `"UNKNOWN"`-as-missing, and `yolo_plate.onnx` wiring in `app.py`.
- **Live Chrome QA (`1440px` desktop & `375px` phone):** `0` JS/runtime errors, `0` external network requests (`219/219` localhost), `0` horizontal overflow at `375px`, Step 2 PII masking confirmed in DOM, breakdown expander starts collapsed.

---

## 🛡️ Responsible AI, Privacy & Anti-Cheat Safeguards

- **Masked everywhere:** `owner_name`, `address`, `chassis_number`, and `engine_number` are masked in Step 2 (locked read-only), Step 3, logs, and downloadable JSON exports. Only last-4 suffixes are compared.
- **Anti-cheat edit lock:** Non-sensitive Step 2 edits set `USER_EDITED_FIELDS`, and **score, registry lookup, and verdict always use the original reading** — edits can never remove a penalty or flip a contradiction to `Consistent`.
- **`"UNKNOWN"` means missing:** Literal `"UNKNOWN"`, blanks, and missing EXIF are never treated as values, matches, or proof of fraud.
- **Transparent scoring:** Rule weights live in one file ([config/rules.toml](config/rules.toml)). The `0–100` trust score is explicitly **rule-based, not a probability**, and warnings never claim `"fraud proven"`.
- **Storage & data hygiene:** Code and `models/yolo_plate.onnx` live inside the repo; private datasets, downloads, caches, and temp files stay strictly outside git (`saakshi/env.py`).

---

## 📁 Project Structure

```text
Saakshi/
├── app.py                        # Wide offline Streamlit dashboard (3 steps)
├── assets/
│   ├── style.css                 # Single offline stylesheet (#F8F7FF / #4F46E5→#6D28D9)
│   └── Screenshot *.png          # 7 synthetic dashboard demo screenshots (no real PII)
├── config/rules.toml             # Single source of truth for regexes, weights & masking
├── .streamlit/config.toml        # Matching Streamlit theme & minimal toolbar
├── models/
│   ├── yolo_plate.onnx           # Fine-tuned YOLOv8n plate detector (CPU ONNX, 12.2 MB)
│   └── yolo_plate.pt             # Trained YOLOv8n checkpoint (6.2 MB)
├── saakshi/
│   ├── anpr.py                   # YOLO ONNX + contour fallback + 2-line plate OCR
│   ├── plates.py                 # Shared standard/BH regexes & positional error fixes
│   ├── rc_reader.py              # Rotation, doc/state classifier & 13 RC fields
│   ├── mock_api.py               # FastAPI mock RC API & swappable HTTP client
│   ├── odometer.py               # Analog/digital/hour-meter reader & age check
│   ├── integrity.py              # EXIF/overlay GPS-time, dHash, slot & ELA hint
│   ├── verifier.py               # Cross-examiner, original-reading scoring & next-photo
│   ├── privacy.py                # Masking helpers for PII/IDs (value, raw, original)
│   ├── models.py                 # Typed dataclasses & is_missing_value()
│   ├── ui_helpers.py             # Upload guards, synthetic cases, Step 2 masking helper
│   ├── predict.py                # One-command batch inference (JSON output)
│   ├── evaluate.py               # Schema checker & P/R/F1/IoU/±1% evaluator
│   ├── score_labels.py           # Scores local hand-labelled CSVs (zero PII printed)
│   ├── splits.py                 # SHA-256 deduplicated train/val/test split builder
│   ├── synthetic_plates.py       # 7-type Indian plate scene generator
│   ├── train_anpr.py             # YOLOv8n training & ONNX export script
│   └── package_submission.py     # Leak-checked archive builder
├── tools/label_helper.py         # Local offline labeller for RC & odometer validation
├── tests/                        # 53 automated pytest unit & regression tests
└── requirements.txt              # Pinned CPU inference dependencies
```

---

## ⚠️ Honest Limitations & Failure Cases

1. **No ground-truth P/R/F1 yet:** Private RC/odometer images are unlabelled; `label_template_rc.csv` (`180` rows) and `label_template_odo.csv` (`118` rows) currently have `0` filled annotations. RC numbers reported above are non-empty *fill rates*, not ground-truth accuracy.
2. **Mis-file detector missed `bonnet` and `damage`:** Heuristic dial-circle cues fired on dark engine bays (`odo_val`: `TP=1, FP=2, FN=2, TN=20`). A small visual classifier is the next upgrade.
3. **CPU latency above `3 s` on dense/rotated inputs:** `odo_val` (`8.3 s` median) and unhardened `RCTest` (`17.1 s`) exceed the `< 3 s` CPU target (upright fast-path already cut rotated RC time by `1.6×–5.8×`).
4. **Regional `NAME:` phrasing:** Delhi/Haryana cards lowered initial `RCTest` `owner_name` fill to `8.7%` (fixed with guarded standalone `NAME:` anchor).
5. **Dataset scope & licence:** `RCTest/` contains RC images only (so `plate`, `odometer`, and `trust_score` stay honestly `null` in batch output). External `witvix` plate data is `CC-BY-NC-4.0` (non-commercial only).

---

## 📚 Attribution (Models, Libraries, Datasets & Licences)

| Component | Name / Version | Source | Licence |
|---|---|---|---|
| Real Indian ANPR dataset | `witvix/indian-truck-license-plates-sample` (`470` photos, `589` plates) | Hugging Face *(excluded from git)* | CC-BY-NC-4.0 *(non-commercial only)* |
| Synthetic plate scenes | `saakshi/synthetic_plates.py` | Generated locally | Project code |
| OCR engine & models | `rapidocr-onnxruntime==1.4.4` (PP-OCRv4 mobile ONNX) | PyPI / PaddleOCR | Apache-2.0 |
| Trained ANPR detector | YOLOv8n fine-tuned (`models/yolo_plate.onnx`, `models/yolo_plate.pt`) | Trained via `saakshi/train_anpr.py` (Ultralytics) | AGPL-3.0 training / non-commercial use |
| ONNX Runtime | `onnxruntime==1.32.0` | PyPI | MIT |
| Computer vision & numerics | `opencv-python==5.1.0.95`, `pillow==13.0.0`, `numpy==2.4.6` | PyPI | Apache-2.0 / HPND / BSD-3 |
| API & HTTP client | `fastapi==0.168.5`, `uvicorn==0.58.0`, `httpx==0.29.0`, `pydantic==2.14.4` | PyPI | MIT / BSD-3 |
| Dashboard UI | `streamlit==1.69.0` | PyPI | Apache-2.0 |
| Testing | `pytest==8.3.5` | PyPI | MIT |

*Note: `paddlepaddle==3.3.1` was tested first and replaced because its Windows oneDNN/PIR executor crashed and non-MKLDNN CPU ran at 37–63 s/image.*

---

<div align="center">
  <sub>Built by <b>Nilesh Sahoo</b> · <a href="https://github.com/1Nilesh0837/Saakshi">github.com/1Nilesh0837/Saakshi</a></sub>
</div>
