.PHONY: check test dry-run ablations

check:
	python scripts/verify_build.py

test:
	pytest -v tests/

dry-run:
	python train.py --config configs/model/small.yaml --dry-run --steps 3

ablations:
	python scripts/run_ablations.py --print-plan
