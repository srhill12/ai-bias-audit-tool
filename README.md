# ⚖️ AI Bias Audit Tool

A Streamlit web application for auditing algorithmic fairness in AI systems, built as a demonstration of applied AI governance principles.

## Overview

This tool audits the **COMPAS Recidivism Risk Score** — the algorithm used in U.S. criminal justice sentencing decisions that was found by ProPublica (2016) to exhibit significant racial bias. The app computes industry-standard fairness metrics, visualizes disparities across demographic groups, and generates a formal audit report aligned with the **NIST AI Risk Management Framework (AI RMF)**.

## Features

- **Automated data loading** from ProPublica's public COMPAS dataset
- **Protected attribute selection**: Race, Sex, or Age Category
- **Fairness metrics computed**:
  - Demographic Parity Difference
  - Disparate Impact Ratio (80% rule)
  - False Positive Rate Parity
  - False Negative Rate Parity
  - Equalized Odds
  - Accuracy by group
- **Configurable thresholds** aligned with NIST AI RMF
- **Visual dashboards** with grouped bar charts and summary scorecards
- **Downloadable formal audit report** in plain text format

## Motivation

AI governance requires practitioners who can do more than cite frameworks — they need to identify, measure, and communicate algorithmic bias with specificity. This tool demonstrates:

- Applied understanding of the NIST AI RMF (MAP, MEA, MGO functions)
- Practical fairness metric computation without relying on black-box libraries
- Translation of technical findings into governance-ready language

## Getting Started

### Prerequisites
- Python 3.9+
- Internet connection (dataset is fetched from GitHub at runtime)

### Installation

```bash
git clone https://github.com/srhill12/ai-bias-audit-tool.git
cd ai-bias-audit-tool
pip install -r requirements.txt
```

### Running the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Usage

1. Select a **Protected Attribute** from the sidebar (Race, Sex, or Age)
2. Choose which groups to compare using the dropdowns
3. Adjust fairness thresholds if needed
4. Review the **Fairness Metrics** tab for the audit scorecard and charts
5. Check the **Data Overview** tab for dataset context
6. Download the **Audit Report** from the Report tab

## Fairness Metrics Explained

| Metric | Definition | Threshold |
|--------|-----------|-----------|
| Demographic Parity Difference | Difference in positive prediction rates between groups | ±0.10 |
| Disparate Impact Ratio | Ratio of positive prediction rates (the "80% rule") | 0.80 – 1.25 |
| False Positive Rate Difference | Difference in rates of incorrect high-risk flags | ±0.10 |
| False Negative Rate Difference | Difference in rates of missed high-risk cases | ±0.10 |

A **false positive** in this context means a person who would NOT have recidivated was incorrectly flagged as high risk — with potentially severe consequences for sentencing.

## NIST AI RMF Alignment

This tool maps to the following AI RMF functions:
- **MAP**: Contextualizes the AI system's use case and potential harms
- **MEA**: Measures bias and fairness metrics quantitatively
- **MGO**: Produces governance recommendations and an audit trail

## Dataset

**Source**: ProPublica COMPAS Analysis (2016)  
**URL**: https://github.com/propublica/compas-analysis  
**Filtering**: Standard ProPublica methodology applied (arrest within 30 days of screening, valid charge degree, valid score text)

## References

- Angwin, J. et al. (2016). *Machine Bias*. ProPublica.
- NIST (2023). *AI Risk Management Framework (AI RMF 1.0)*. National Institute of Standards and Technology.
- Chouldechova, A. (2017). *Fair prediction with disparate impact: A study of bias in recidivism prediction instruments*.

## Author

Steven Hill — Purdue University MSAI Candidate | AI Governance, Responsible AI & Adoption Enablement

[LinkedIn](https://linkedin.com/in/stevenrhill) | [GitHub](https://github.com/srhill12)
