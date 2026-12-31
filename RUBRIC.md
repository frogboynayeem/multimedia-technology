# RUBRIC.md — Course Project Guidelines & Grading Checklist

**Source:** `Final_Presentation&Report_(1).pdf` (Multimedia Technology Course Project Guidelines; overrides prompt defaults on any conflict).

## 1. Mandatory Curricular Requirements
| # | Requirement | Status in v2 | Verification |
|---|---|---|---|
| R1 | Must explicitly involve multimedia modalities (audio processing; no pure NLP/text-only project) | Planned / Enforced | Speech watermarking, neural & traditional audio codecs, spectral/phase ablations, playable A/B audio demos |
| R2 | Independent project under **Applications Track** (or Models Track) | Applications Track | Zero model training; rigorous measurement study using pretrained open models |
| R3 | Oral presentation using PPT, **~10 minutes** | Planned | 14–16 concise slides, one finding per slide, speaker notes timed to ~9.5 min |
| R4 | Final Report as PDF | Planned | Named strictly `[your name+student ID].pdf` → **`MoshfiqurRahmanNayeem+2023030060.pdf`** |
| R5 | Supplementary Materials (code, extra analysis) as separate PDF or ZIP | Planned | **`MoshfiqurRahmanNayeem+2023030060_code.zip`** + public GitHub repo |
| R6 | File naming convention: `[your name+student ID]` | Enforced | `MoshfiqurRahmanNayeem+2023030060.pdf` and `MoshfiqurRahmanNayeem+2023030060_code.zip` |

## 2. Required Sections (BOTH Presentation AND Final Report)
1. **Project Title & Author** — descriptive title, author name (`Moshfiqur Rahman Nayeem`), student ID (`2023030060`).
2. **Introduction** — problem, why it matters, concise high-level overview of results.
3. **Related Work** — published literature, compare & contrast similarities and differences.
4. **Data Specification** — type, source, scale (size), preprocessing, filtering, cleaning, disjoint splits.
5. **Method Design** — approach, justification, alternatives considered, course skills applied.
6. **Experiments & Analysis** — graphs, tables, figures, causal ablations, statistical rigor.
7. **Conclusion & Outlook** — key results, lessons learned, constructive future directions.

## 3. Evaluation & Grading Criteria (100%)

### Creativity (20%)
- Original, concrete experimental setup & insights going beyond a basic wrapper benchmark.
- **v2 Target:**
  - Multi-watermark × multi-codec matrix (**3+ watermarks × 5+ neural codecs + 3 traditional codecs**).
  - Quantifying **detector-specific negative-control drift** (e.g., EnCodec raising AudioSeal clean FPR) and comparing **pooled vs. clean-only vs. per-condition** calibration thresholds.
  - **Causal ablations** isolating bandwidth, resampling, phase scrambling, and bitrate/quantizer depth — never claiming untested causes.
  - Cross-domain robustness checks (noisy speech / Mandarin when compute permits) and **ASR loop-flagging** sensitivity.

### Clarity (40%)
- Logical flow, uncluttered slides, crisp visual hierarchy, plain readable English, effective charts & tables.
- **v2 Target:**
  - One finding per slide, restrained color palette, readable typography, zero overlapping labels.
  - Every PDF page and PPTX slide rendered to PNG and visually inspected for layout faults using `/impeccable` critique standards.
  - Playable A/B audio demos embedded cleanly in slides.
  - `DEFENSE.md` with 20 simple-English Q&As + 1-page study sheet.

### Robustness (40%)
- Rigorous validation, careful limitations, justified design choices & hyperparameters, reproducible artifacts.
- **v2 Target:**
  - Speaker-disjoint `dev-clean` calibration (`n=500`) and `test-clean` evaluation (`n=500`), fixed seeds, paired clean negative controls on **every** watermarked clip.
  - Detector-specific thresholds frozen on calibration data; **measured test FPR reported beside every TPR**.
  - 95% **speaker-level cluster bootstrap CIs** + **Benjamini–Hochberg FDR** correction for multiple comparisons.
  - Automated claim verification (`check_claims.py`) failing on any mismatch between prose/tables/slides and `results/`.
  - All unit tests passing; clean fresh-clone reproduction from saved scores.
  - Accurate AI assistance disclosure & honest reporting of negative results, drops, and cuts.

## 4. Hostile-Examiner Pass Criteria
- No major issue on any RUBRIC item (max 3 revision rounds).
- Zero unverified numbers, citations, or model names.
- Every causal claim directly backed by an ablation table/figure.
