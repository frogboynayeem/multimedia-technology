.PHONY: data test run_pilot run_eval figures report slides zip all

PYTHON ?= python3

data:
	$(PYTHON) -m src.data_prep --config configs/default.yaml --data-root /home/antigravity/data_cache/LibriSpeech

test:
	$(PYTHON) -m pytest -v tests/

run_pilot:
	$(PYTHON) -m src.analysis --mode pilot --results-dir results

run_eval:
	$(PYTHON) -m src.analysis --mode full --results-dir results

figures:
	$(PYTHON) -m src.figures --results-dir results --out-dir figures

slides:
	$(PYTHON) -m src.build_slides --results-dir results --figures-dir figures --demos-dir demos --out deliverables/NeuralCodecLaundering_Slides.pptx

report:
	$(PYTHON) -m src.build_report --results-dir results --figures-dir figures --out deliverables/MoshfiqurRahmanNayeem+2023030060.pdf

zip:
	$(PYTHON) -m src.package_zip --out deliverables/MoshfiqurRahmanNayeem+2023030060_code.zip

all: test run_eval figures slides report zip
