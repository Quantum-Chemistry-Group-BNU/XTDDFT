# Maintaining the XTDDFT documentation · 文档维护

## Local preview · 本地预览

Run these commands from the repository root. 从仓库根目录运行以下命令。

```bash
python -m pip install -e ".[docs]"
make -C docs all
python -m http.server 8000 --directory docs/_build/html
```

Open [English](http://localhost:8000/en/) or [简体中文](http://localhost:8000/zh_CN/).
To build one language, replace `all` with `html-en` or `html-zh`.

点击上面的链接预览。只构建一种语言时，将 `all` 换成 `html-en` 或 `html-zh`。

## Translations · 翻译

Edit the English pages in [source/](source/), then run `make -C docs update-po`.
Review new and fuzzy entries in the [Chinese catalogs](locale/zh_CN/LC_MESSAGES/).
Remove obsolete entries marked with `#~` and rebuild both languages.

修改英文原文后，运行 `make -C docs update-po`。翻译新增条目，核对标记为
`fuzzy` 的译文，清理以 `#~` 开头的废弃条目，再构建中英文文档。

## Notebooks · 示例

Sphinx displays saved results without running the notebooks. To refresh a CPU
example, install XTDDFT, Jupyter, nbconvert and matplotlib, then run the command
below. Keep the results and figures. Remove timing logs and execution timestamps
before committing.

Sphinx 直接展示已保存的结果。更新 CPU 示例时，先安装 XTDDFT、Jupyter、
nbconvert 和 matplotlib，再运行以下命令。提交前请保留计算结果和图表，
清理计时日志与执行时间戳。

```bash
jupyter nbconvert --to notebook --execute --inplace docs/source/examples/01_xtda_open_shell.ipynb
```

## Read the Docs

Use the same repository for the English project (`xtddft`) and its Simplified
Chinese translation (`xtddft-zh-cn`). Set each project's language in **Admin →
Settings**. Link the Chinese project under **Admin → Translations** in the English
project. Builds use [the repository configuration](../.readthedocs.yaml) and
[requirements.txt](requirements.txt). AutoAPI uses the English docstrings.

英文项目和简体中文项目使用同一仓库。在各自的 **Admin → Settings** 中设置语言，
然后在英文项目的 **Admin → Translations** 中关联中文项目。构建配置见
[`.readthedocs.yaml`](../.readthedocs.yaml)，依赖见 [requirements.txt](requirements.txt)。
自动生成的 API 参考保留英文文档字符串。
