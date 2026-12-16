# Building the presentation

Build from this directory so the relative image paths resolve. Use `latexmk` to
run the required LaTeX passes and update Beamer's dynamically calculated frame
total; a single cold `pdflatex` pass can leave the footer showing `/1`.

```sh
mkdir -p /tmp/seminar-presentation-build
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -outdir=/tmp/seminar-presentation-build presentation.tex
```

The generated PDF is `/tmp/seminar-presentation-build/presentation.pdf`.
