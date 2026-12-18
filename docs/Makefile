# Makefile for XTDDFT bilingual Sphinx documentation

SPHINXBUILD   ?= sphinx-build
SPHINXINTL    ?= sphinx-intl
SOURCEDIR     = source
BUILDDIR      = _build
LOCALEDIR     = locale
GETTEXTDIR    = $(BUILDDIR)/gettext

.PHONY: help html html-en html-zh all gettext update-po clean
.NOTPARALLEL:

help:
	@echo "XTDDFT documentation build targets:"
	@echo "  make html-en    Build English HTML docs into $(BUILDDIR)/html/en"
	@echo "  make html-zh    Build Chinese HTML docs into $(BUILDDIR)/html/zh_CN"
	@echo "  make all        Build both English and Chinese HTML docs"
	@echo "  make gettext    Extract translatable .pot catalogs"
	@echo "  make update-po  Update zh_CN .po files from extracted .pot catalogs"
	@echo "  make clean      Remove generated build artifacts"

html: html-en

html-en:
	$(SPHINXBUILD) -b html -D language=en $(SOURCEDIR) $(BUILDDIR)/html/en

html-zh:
	$(SPHINXBUILD) -b html -D language=zh_CN $(SOURCEDIR) $(BUILDDIR)/html/zh_CN

all: html-en html-zh

gettext:
	$(SPHINXBUILD) -b gettext $(SOURCEDIR) $(GETTEXTDIR)

update-po: gettext
	rm -rf $(GETTEXTDIR)/autoapi
	$(SPHINXINTL) update -p $(GETTEXTDIR) -d $(LOCALEDIR) -l zh_CN

clean:
	rm -rf $(BUILDDIR) $(SOURCEDIR)/autoapi
	find $(LOCALEDIR) -name '*.mo' -delete 2>/dev/null || true
