baseline:
	PYTHONPATH=src python scripts/run_baseline.py
compare:
	PYTHONPATH=src python scripts/compare.py
test:
	pytest -q
