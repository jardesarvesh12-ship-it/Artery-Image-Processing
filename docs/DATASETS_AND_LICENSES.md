# Phase 2: Public Coronary Angiography Datasets, Formats & Licensing Audit

> **Scope & Honesty Policy:** This document records only verified public datasets, their documented licenses, exact formats, resolutions, bit depths, and known limitations. No dataset labels, splits, or 16-bit properties are fabricated.

---

## 1. Candidate Dataset Matrix

| Dataset | Source / Primary Publication | License | Format & Bit Depth | Resolution | Size & Annotations | Primary Role in This Project |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ARCADE** | Zenodo (`10.5281/zenodo.10390295`), Popov et al., *Scientific Data* (2024) | **CC0 1.0 Universal** (Public Domain) | 8-bit grayscale `.png` (extracted from clinical DICOM) | `512 × 512` | 3,000 images: 1,500 SYNTAX vessel segmentation (26 classes) + 1,500 stenosis; pre-split 1,000 / 200 / 300 | **Primary** supervised training, validation, and testing for PT & FS vessel attention/segmentation |
| **DCA1** | UMAE T1-León / CIMAT, Cervantes-Sanchez et al., *Applied Sciences* (2019) | **MIT License** (public mirrors) / Academic research terms | 8-bit grayscale `.pgm` | `300 × 300` | 134 angiograms with expert cardiologist binary vessel masks | **Secondary** cross-dataset generalization & vessel-preservation test set |
| **CoronaryDominance** | Sber AI Lab, Hugging Face (`BearSubj13/CoronaryDominance`) | **CC0 1.0 Universal** | `.npz` compressed NumPy grayscale cine arrays | Multi-view angiogram frames | Multi-view invasive coronary angiogram cine studies + dominance labels | **Primary real cine sequence** benchmark (multi-frame throughput, CNR, background suppression; no pixel masks) |
| **CardioSYNTAX** | Sber AI Lab, Zenodo (`14005818`), Ponomarchuk / Kruzhilov et al. | **CC BY 4.0** (Attribution required) | `.npz` compressed NumPy grayscale cine arrays | Multi-view angiogram frames | Multi-view invasive coronary angiogram studies + clinical SYNTAX tags | **Optional supplementary** cine sequence testing (with CC BY 4.0 attribution) |
| **Danilov Stenosis Dataset** | Mendeley Data (Danilov et al.) | **CC BY 4.0** (Attribution required) | Extracted grayscale frames (8-bit) | `512 × 512` to `1000 × 1000` | Clinical angiogram frames (Siemens Coroscop / GE Innova) with stenosis bounding boxes | **Optional** multi-resolution stress testing (no full vessel masks) |
| **XCAD** | Ma et al., *ICCV* (2021) (GE Innova IGS 520) | **No standardized open license bundled** (academic research only) | Single-channel image frames | `512 × 512` | 1,621 train + 126 radiologist-annotated test vessel masks | **Not bundled/redistributed** due to ambiguous licensing; documented for reference only |
| **`pydicom` Built-in Test Data** | `pydicom.examples` (`pydicom` / `pydicom-data`) | **MIT License** | 16-bit & multi-frame DICOM (CT, MR, US) | Varies | Standard DICOM compliance test files (not coronary XA) | Unit-testing DICOM container parsing, `RescaleSlope/Intercept`, `PhotometricInterpretation`, and multi-frame loops |
| **16-Bit Physics-Informed Synthetic Phantoms (Project-Generated)** | Generated deterministically by project evaluation scripts | **Project License (MIT)** | True 16-bit `uint16` / 12-bit dynamic range (`.png` / `.tiff` / `.dcm`) | `512 × 512`, `1024 × 1024` | Paired `(clean_vessel_phantom, rib_spine_lung_clutter + quantum_noise, vessel_mask)` | **Mandatory** for 16-bit precision validation, true paired PSNR/SSIM evaluation, and controlled rib/spine suppression testing |

---

## 2. Critical Dataset Findings & Limitations

### 2.1 Absence of Public 16-Bit Paired "Clean vs. Rib/Noise" Clinical Ground Truth
1. **Bit Depth Gap:** Publicly accessible coronary angiography segmentation datasets (**ARCADE**, **DCA1**) are distributed as **8-bit PNG/PGM** frames exported from clinical DICOM systems rather than raw 12-bit/16-bit DICOM cine files.
2. **Paired Enhancement Ground Truth Gap:** In real clinical X-ray angiography, no "ground-truth image without ribs, spine, lungs, and quantum noise" exists for the same patient frame.
3. **Engineering Mitigation (Honest & Reproducible):**
   - **16-bit processing integrity** is validated on (a) real 16-bit DICOM test containers (`pydicom`), (b) 16-bit lossless PNG/TIFF round-trips, and (c) calibrated 16-bit synthetic coronary cine phantoms with 12-bit/16-bit intensity ranges.
   - **8-bit clinical images** (ARCADE, DCA1, CoronaryDominance) are promoted cleanly into the pipeline with explicit bit-depth provenance metadata (`source_bit_depth = 8`, `container_dtype = uint16` or normalized `float32`) without claiming they originated as 16-bit clinical acquisitions.

### 2.2 Patient-Level Data Leakage Prevention
- **Risk:** Cine angiography extracts multiple consecutive frames from the same catheterization run/patient. Random frame-level splitting causes severe data leakage (memorizing patient anatomy/ribs across train and test).
- **Split Policy:**
  1. For **ARCADE**, preserve the official `train` (1,000), `val` (200), `test` (300) partitions. A perceptual dHash audit (Hamming ≤ 4) on the full ARCADE set revealed **27 near-duplicate frame pairs between train/val**, **45 between train/test**, and **22 between val/test**. These originate from adjacent cine frames of the same catheterization run. Because reshuffling would break official benchmark comparability, the official splits are used as-is and leakage counts are reported transparently in `weights/*_meta.json`.
  2. For **CoronaryDominance / CardioSYNTAX** cine studies, split strictly by **study / patient ID**, never by individual frame.
  3. For **DCA1**, reserve primarily as an **unseen external test benchmark** (or split strictly at study level) to test cross-hospital generalization.

### 2.3 Metric Applicability Mapping (No Misleading Metrics)

| Metric | Applicable Datasets | Validated Assumption / Why Used |
| :--- | :--- | :--- |
| **Dice, IoU, Sensitivity, Precision** | **ARCADE**, **DCA1**, Synthetic Phantoms | Requires pixel-level vessel segmentation masks; quantifies vessel recovery vs. false-positive hallucination. |
| **Centerline Continuity (`clDice` / Skeleton Recall)** | **ARCADE**, **DCA1**, Synthetic Phantoms | Measures preservation of thin distal branches and vascular connectivity without fragmentation. |
| **PSNR & SSIM** | **Synthetic 16-bit Phantoms** (paired clean vessel vs. noisy+rib/spine input) | Requires a true noise-free, bone-free reference image; **not valid** on real clinical angiograms where no clean reference exists. |
| **CNR (Contrast-to-Noise Ratio)** | **ARCADE**, **DCA1**, **CoronaryDominance**, Real Clinical DICOM | Valid without a clean reference when vessel ROI (from mask or high-confidence centerline) and surrounding background ROI are compared. |
| **Background Variance / Rib-Suppression Ratio** | **All datasets** (including unannotated cine frames) | Quantifies reduction of low/mid-frequency background clutter and noise while checking edge preservation. |

---

## 3. Reproducible Download & Attribution Rules

- **Primary Training/Eval Dataset (No Authentication Required):** ARCADE via Zenodo (`https://zenodo.org/records/10390295`, CC0 1.0).
- **Secondary Generalization Dataset:** DCA1 via official CIMAT / open mirror (`MIT` / academic citation to Cervantes-Sanchez et al., 2019).
- **Real Cine Benchmark:** `CoronaryDominance` via Hugging Face (`BearSubj13/CoronaryDominance`, CC0 1.0).
- **Attribution Notice:** Any usage of **CardioSYNTAX** or **Danilov** datasets must retain **CC BY 4.0** attribution; **XCAD** is excluded from automated download/redistribution due to its unspecified open-source license.
