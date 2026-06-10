# AI X-ray Truck Inspection System PoC

**Digital Cargo Passport for border and customs truck inspection workflows.**

This repository contains a working Proof of Concept (PoC) for an AI-assisted X-ray truck inspection system. The system registers a truck at the first checkpoint, creates a baseline cargo manifest from the reference X-ray scan, compares future checkpoint scans against that baseline, highlights anomalies, generates alerts, and exports an audit-ready PDF inspection report.

> **Recommended GitHub visibility:** Private repository for client review and controlled pilot discussions.

---

## 1. What the PoC Demonstrates

The PoC is designed to demonstrate the operational workflow rather than claim production-grade inspection accuracy without client-owned X-ray datasets.

It covers:

- Truck plate lookup and baseline registration
- Reference X-ray scan and current checkpoint scan comparison
- Digital Cargo Passport / baseline manifest
- LocateAnything-style grounding prompts for cargo zones
- Baseline-aware AI reconciliation to reduce false positives
- Missing, added, quantity-changed, rearranged, and weight-mismatch detection
- Alerts, audit log, dashboard, analytics, and PDF report generation
- Google Colab-ready deployment path with Gradio UI

---

## 2. Live Workflow

```text
Register Truck
   ↓
Upload Reference X-ray Scan
   ↓
Create Baseline Manifest
   ↓
Upload Current Checkpoint Scan
   ↓
AI Grounding + Baseline Reconciliation
   ↓
Decision: PASS / WARNING / FAIL
   ↓
Alerts + Audit-ready PDF Report
```

---

## 3. Key Screens

### Scan Monitor

![Scan Monitor](docs/screenshots/scan_monitor_result.png)

### Register New Truck

![Register New Truck](docs/screenshots/register_new_truck.png)

### Proposal Preview

![Proposal Page 1](docs/screenshots/proposal_page_1.png)

---

## 4. AI Approach

The PoC combines several layers:

### 4.1 LocateAnything-style Grounding

Natural-language prompts are issued against the X-ray scan to locate cargo categories such as boxes, crates, pipes, electronics, containers, bags, bottles, machinery, and construction materials.

### 4.2 Baseline-aware Reconciliation

The current checkpoint scan is not evaluated in isolation. It is reconciled against the registered baseline scan for the same truck plate. This reduces false positives and keeps the manifest consistent.

### 4.3 Change Detection

The system compares reference and current scans to identify missing cargo, unauthorized added cargo, quantity changes, rearranged zones, and weight mismatch.

### 4.4 Decision Engine

The decision engine combines checklist validation, weight delta, visual changes, and detected anomalies into a clear inspection decision: **PASS**, **WARNING**, or **FAIL**.

---

## 5. Important Note on Quantity

The PoC uses **quantity estimation**, not absolute item counting.

X-ray images alone cannot always determine exact unit-level quantities for stacked, overlapping, or packed goods such as clothing, textiles, bags, and mixed boxes. The system estimates quantity based on cargo zone size, X-ray density, baseline comparison, detected object regions, and weight delta.

For a production pilot, quantity accuracy should be calibrated using customs manifest data, real X-ray samples, product-specific counting rules, and operator validation feedback.

---

## 6. Repository Structure

```text
.
├── app.py
├── Run_On_Colab.ipynb
├── requirements.txt
├── assets/
├── core/
├── data/
│   ├── trucks/
│   ├── reference/
│   ├── current/
│   └── reports/
└── docs/
```

---

## 7. Run Locally

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate     # Windows

pip install -r requirements.txt
python app.py
```

---

## 8. Run on Google Colab

1. Upload this repository folder or zip to Google Drive.
2. Open `Run_On_Colab.ipynb`.
3. Run the setup cells.
4. Start the Gradio app.
5. Open the public Gradio link.

---

## 9. Recommended Demo Scenarios

Use controlled scenarios for client presentation:

1. **Normal checkpoint:** same cargo and accepted weight range → PASS.
2. **Weight mismatch:** same cargo with material weight deviation → WARNING / FAIL.
3. **Missing cargo:** baseline item not detected in current scan → FAIL.
4. **Unauthorized added cargo:** new product appears outside baseline manifest → FAIL.

---

## 10. Production Pilot Plan

For production readiness, the next phase should include:

1. Collect representative customs X-ray samples
2. Define cargo categories and manifest mapping
3. Calibrate detection thresholds with real checkpoint data
4. Validate quantity estimation against declared manifests
5. Integrate with customs inspection systems
6. Add user roles, approval workflow, and secure audit retention
7. Conduct UAT with inspection officers
8. Measure KPIs and refine model performance

---

## 11. Pilot Success KPIs

Suggested KPIs:

- End-to-end inspection workflow completed in under 2 minutes per truck
- PDF report generated for every inspection
- Plate ID, checkpoint, weight, scan images, alerts, and decision linked in one audit trail
- Reduced manual comparison time
- Improved detection of high-priority anomalies
- Model tuning plan validated against client-provided X-ray samples

---

## 12. Confidentiality

This repository is prepared for PoC review and controlled client evaluation. It should not be treated as a final production implementation without additional security hardening, integration work, dataset validation, and model calibration.
