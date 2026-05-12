.PHONY: help install download train error-analysis report test verify full-run api app clean

help:
	@echo "Available commands:"
	@echo "  make install         Install dependencies"
	@echo "  make download        Download raw dataset"
	@echo "  make train           Train and compare models"
	@echo "  make error-analysis  Analyze best-model errors"
	@echo "  make report          Generate the final DOCX report"
	@echo "  make test            Run tests"
	@echo "  make verify          Verify final project structure"
	@echo "  make full-run        Download data, train, analyze errors, test, and verify"
	@echo "  make api             Run FastAPI service"
	@echo "  make app             Run Streamlit UI"
	@echo "  make clean           Remove generated artifacts"

install:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt

download:
	python scripts/download_data.py

train:
	python -m src.train

error-analysis:
	python -m src.error_analysis

report:
	python scripts/generate_report.py

test:
	pytest tests -q

verify:
	python scripts/verify_project.py

full-run: download train error-analysis test verify

api:
	uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

app:
	streamlit run app/streamlit_app.py

clean:
	python -c "from pathlib import Path; [p.unlink() for pattern in ['outputs/*.csv','outputs/*.json','figures/*.png','models/*.joblib','data/processed/*.csv'] for p in Path('.').glob(pattern) if p.is_file()]"
