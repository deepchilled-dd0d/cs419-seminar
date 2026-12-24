# CS419 Seminar — ColPali

Our seminar on [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449v6). We explain how it retrieves document pages directly from images and compare it with OCR + BM25 on four English ViDoRe tasks.

## Find your way around

- [Report](docs/report/main.tex) · [build instructions](docs/report/README.md)
- [Presentation](docs/presentation/presentation.tex) · [build and offline demo](docs/presentation/README.md)
- [Speaker notes](docs/summary/speaker_notes.md) and [Q&A](docs/summary/qa.md)
- [Experiment setup and notebooks](src/README.md)
- [Results and comparison](docs/results/comparison.md)
- [Task plan](docs/management/tasks.md) and [review checklist](docs/management/review_checklist.md)

## Build the report and slides

With LaTeX and `latexmk` installed, run from the repository root:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd docs/report/main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd docs/presentation/presentation.tex
```

The PDFs appear beside their source files. Generated PDFs, model weights and full datasets stay out of Git.
