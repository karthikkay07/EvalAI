from __future__ import annotations

import wikipediaapi

from evalai.corpus.base import CorpusDoc


def load_wikipedia(title: str, lang: str = "en") -> list[CorpusDoc]:
    if not title.strip():
        return []
    wiki = wikipediaapi.Wikipedia(
        user_agent="evalai/0.2 (https://github.com/karthikkay07/EvalAI)", language=lang
    )
    page = wiki.page(title)
    if not page.exists():
        return []
    url = f"https://{lang}.wikipedia.org/wiki/{page.title.replace(' ', '_')}"
    return [
        CorpusDoc(
            doc_id=url,
            title=page.title,
            text=f"{page.title}\n\n{page.text}",
            source="wikipedia",
            metadata={"url": url, "lang": lang},
        )
    ]
