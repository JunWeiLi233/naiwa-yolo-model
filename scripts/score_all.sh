#!/bin/sh
# usage: score_all.sh WEIGHTS TAG   box confidence is chosen on normal validation and reused; yes/no threshold is chosen on all validation. Never reads test.
.venv/bin/python scripts/evaluate.py $1 dataset_v11 val --errors .audit/$2_err.json | tee .audit/$2_val.txt
C=$(sed -n 's/^val:.*conf=\([0-9.]*\).*/\1/p' .audit/$2_val.txt)
.venv/bin/python scripts/evaluate.py $1 dataset_hard val --conf $C --errors .audit/$2_hard.json | tee -a .audit/$2_val.txt
.venv/bin/python scripts/evaluate.py $1 dataset_animals val --conf $C --errors .audit/$2_animals.json | tee -a .audit/$2_val.txt
.venv/bin/python scripts/gallery_score.py $1 dataset_v11 dataset_gallery dataset_animals val --errors .audit/$2_gallery.json | tee -a .audit/$2_val.txt
