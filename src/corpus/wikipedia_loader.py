from __future__ import annotations

from dataclasses import dataclass

import wikipediaapi


@dataclass
class CorpusDoc:
    doc_id: str
    title: str
    text: str
    source: str
    metadata: dict


def load_wikipedia(title: str, lang: str = "en") -> list[CorpusDoc]:
    if not title.strip():
        return []
    wiki = wikipediaapi.Wikipedia(user_agent="llm-eval-framework/1.0", language=lang)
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
