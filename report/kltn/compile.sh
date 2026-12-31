#!/bin/bash
# Biên dịch báo cáo; kết quả là main.pdf trong cùng thư mục.
set -e
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -c main.tex
