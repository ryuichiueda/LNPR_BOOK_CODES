# venvでJupyter Notebook 7を使用する

リポジトリ（`LNPR_BOOK_CODES`）内で以下を実行してください。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install ipykernel notebook matplotlib scipy ipympl ipywidgets pandas seaborn
python -m ipykernel install --user --name=lnpr --display-name "Python (.venv)"
```

Jupyter Notebookの立ち上げは次のコマンドを使います。

```bash
python -m notebook
```
