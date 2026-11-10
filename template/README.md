# Kaobook Seminar 1 report template

Vietnamese report template for the Biometrics Seminar 1 assignment. It keeps
the kaobook class, uses A4 paper and 10pt type, with a restrained HCMUS-style
cover with blue rules and the required TC1--TC5 sections. The report body keeps
kaobook's default black styling. Each report chapter and appendix includes
kaobook's margin mini table of contents (\verb|\margintoc|).

## Files

- `main.tex` — the report template. Replace the bracketed prompts and group
  details with your own verified content.
- `kaobook.cls`, `kao.sty`, `kaorefs.sty`, `kaotheorems.sty` — the vendored
  class and its support packages.
- `logo.png` — optional school logo; put it beside `main.tex`. If it is absent,
  the cover shows a reminder box instead.

## The class IS bundled (and why)

Unlike a CTAN class, `kaobook` is not on TeX Live — it ships only from its
GitHub repository, so this download vendors the files needed to compile
straight away. The template uses a standard `thebibliography` list for
numbered references; format entries in IEEE style and cite them in the text.

## Building

    pdflatex main
    pdflatex main

Run both passes to update the table of contents, lists of figures/tables, and
cross-references. The report template does not require `makeindex`.

The seminar requires 8--10 pages of main content, excluding the cover,
references, and appendices. The template includes the required report sections
and front matter, but the group is responsible for meeting the length limit and
removing all bracketed instructions before submission.

## Licence

`kaobook` is licensed **LPPL-1.3c**, © Francesco Marotta. The vendored files
are unmodified copies of the upstream class; see
https://github.com/fmarotta/kaobook for the source and full documentation
(the `examples/` directory there has several complete sample books).

The report text and placeholders are provided as an editable assignment
template and carry no additional restrictions.
