# Final Report Guide

This project includes a final report in both DOCX and PDF formats:

```text
reports/Customer_Churn_Final_Report.docx
reports/Customer_Churn_Final_Report.pdf
```

## Regenerate the DOCX report

After running model training and error analysis, generate the report with:

```bash
make report
```

Manual equivalent:

```bash
python scripts/generate_report.py
```

The report generator reads:

```text
outputs/metrics_summary.csv
figures/report_model_comparison.png
```

If `outputs/metrics_summary.csv` is missing, the script uses the current baseline metrics embedded in the report script. For the most accurate report, run the full workflow first:

```bash
make download
make train
make error-analysis
make report
```

## Export PDF

The included PDF was exported from the DOCX version. If you regenerate the DOCX locally, export it to PDF using Microsoft Word or LibreOffice.

## Recommended submission files

For a final academic or portfolio submission, include:

```text
README.md
requirements.txt
notebooks/
src/
api/
app/
tests/
docs/
reports/Customer_Churn_Final_Report.pdf
reports/Customer_Churn_Final_Report.docx
outputs/metrics_summary.csv
figures/report_model_comparison.png
```

Model files in `models/` are optional for GitHub because they can be regenerated with `make train`.
