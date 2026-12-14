RAW ?= raw

$(RAW)/train.csv:
	mkdir -p $(RAW)
	for s in train val test; do curl -sSfL -o $(RAW)/$$s.csv https://huggingface.co/datasets/Maxscha/commitbench/resolve/main/$$s.csv; done

data: $(RAW)/train.csv
	python src/prepare.py --raw $(RAW) --out data
	python src/funnel.py $(RAW)/train.csv

train: data
	python src/train.py

wild:
	bash scripts/mine.sh
	python src/mine_wild.py logs/*.log
	python src/evaluate_extra.py

all: train wild
.PHONY: data train wild all
