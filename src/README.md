# llm-eval-framework

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# or: pip install -e .
streamlit run dashboard/app.py
```

CLI run example:

```powershell
python run_eval.py --question "What is RAG?" --wiki-title "Retrieval-augmented generation"
```
