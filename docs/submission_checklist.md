# Final Submission Checklist

Use this checklist before submitting the project or uploading it to GitHub.

## Required Project Components

- [ ] `README.md` explains the project clearly.
- [ ] Dataset source is documented in `data/data_source.md`.
- [ ] Dataset can be downloaded using `python scripts/download_data.py` or `make download`.
- [ ] EDA notebook exists.
- [ ] Model training notebook exists.
- [ ] Error analysis notebook exists.
- [ ] Reusable source code exists under `src/`.
- [ ] At least two machine learning algorithms are trained.
- [ ] Model comparison table is generated.
- [ ] Best model is selected with a written rule.
- [ ] API exists under `api/`.
- [ ] UI exists under `app/`.
- [ ] Final report exists in DOCX and PDF.
- [ ] Tests pass.

## Local Commands to Run

```bash
make install
make download
make train
make error-analysis
make test
make report
```

Then test API:

```bash
make api
```

Open:

```text
http://127.0.0.1:8000/docs
```

Then test UI in a separate terminal:

```bash
make app
```

Open:

```text
http://localhost:8501
```

## Files That Should Not Be Uploaded

- `.venv/`
- `__pycache__/`
- `.ipynb_checkpoints/`
- local temporary files
- private notes
- unnecessary large artifacts

## Files That Should Be Uploaded

- `README.md`
- `requirements.txt`
- `Makefile`
- `src/`
- `api/`
- `app/`
- `notebooks/`
- `tests/`
- `docs/`
- `cards/`
- `scripts/`
- `reports/`
- `LICENSE`
- `.gitignore`
