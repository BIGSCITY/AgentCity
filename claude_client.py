import asyncio
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import warnings
import requests
from claude_agent_sdk import tool
from dotenv import load_dotenv

from agents import AppPaths, setup_logger
from agents.core.orchestrator import AgentOrchestrator


paths = AppPaths()
ARTICLE_CATALOG_PATH = paths.article_catalog


def _resolve_project_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    candidate = Path(path_value)
    if not candidate.is_absolute():
        candidate = paths.root / candidate
    return candidate


def _append_article_record(record: dict) -> None:
    ARTICLE_CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing: List[dict] = json.loads(ARTICLE_CATALOG_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        existing = []

    # Avoid duplicates by title + conference
    signature = (record.get("title"), record.get("conference"))
    for item in existing:
        if (item.get("title"), item.get("conference")) == signature:
            item.update(record)
            ARTICLE_CATALOG_PATH.write_text(
                json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return

    existing.append(record)
    ARTICLE_CATALOG_PATH.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8"
    )

@tool(
    "catalog_article",
    "Persist metadata about a located research paper and its saved PDF",
    {
        "title": str,
        "conference": str,
        "datasets": str,
        "repo_url": str,
        "pdf_path": str,
        "notes": str,
        "model_name": str,
    },
)
async def catalog_article(args):
    record = {
        "title": args.get("title", "").strip(),
        "conference": args.get("conference", "").strip(),
        "datasets": args.get("datasets", ""),
        "repo_url": args.get("repo_url", ""),
        "repo_path": args.get("repo_path", ""),
        "pdf_path": args.get("pdf_path", ""),
        "notes": args.get("notes", ""),
        "model_name": args.get("model_name", ""),
    }
    if not record["title"]:
        return {
            "content": [
                {
                    "type": "text",
                    "text": "catalog_article failed: title is required.",
                }
            ]
        }

    _append_article_record(record)
    return {
        "content": [
            {
                "type": "text",
                "text": f"Catalog updated for {record['title']}",
            }
        ]
    }


def _fetch_arxiv_metadata(arxiv_id: str) -> Dict[str, Any] | None:
    """Fetch paper metadata from arXiv API."""
    try:
        api_url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
        resp = requests.get(api_url, timeout=10)
        if resp.status_code != 200:
            return None
        import xml.etree.ElementTree as ET
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entry = root.find("atom:entry", ns)
        if entry is None:
            return None
        title_el = entry.find("atom:title", ns)
        abstract_el = entry.find("atom:summary", ns)
        published_el = entry.find("atom:published", ns)
        title = title_el.text.strip().replace("\n", " ") if title_el is not None else ""
        abstract = abstract_el.text.strip().replace("\n", " ") if abstract_el is not None else ""
        published = published_el.text.strip() if published_el is not None else ""
        year = None
        if published:
            year_match = re.match(r"(\d{4})", published)
            if year_match:
                year = int(year_match.group(1))
        return {
            "arxiv_id": arxiv_id,
            "title": title,
            "abstract": abstract,
            "year": year,
            "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        }
    except Exception:
        return None


@tool(
    "search_paper",
    "Search for academic papers on arXiv using Google Search API. Returns paper metadata including title, abstract, arxiv_id, and URLs.",
    {
        "query": str,
        "num": int,
        "end_date": str,
    },
)
async def search_paper(args):
    """Search for papers and return detailed metadata."""
    api_key = os.getenv("SERPER_API_KEY", "").strip()
    if not api_key:
        return {
            "is_error": True,
            "content": [{"type": "text", "text": "SERPER_API_KEY not configured. Use WebSearch instead."}],
        }
    url = "https://google.serper.dev/search"
    query = args.get("query")
    num = args.get("num", 10)
    end_date = args.get("end_date")

    if not query:
        return {
            "content": [{"type": "text", "text": "search_paper failed: query is required"}]
        }

    search_query = f"{query} site:arxiv.org"
    if end_date:
        try:
            parsed_date = datetime.strptime(end_date, '%Y%m%d').strftime('%Y-%m-%d')
            search_query = f"{query} before:{parsed_date} site:arxiv.org"
        except Exception:
            pass

    payload = json.dumps({
        "q": search_query,
        "num": num,
        "page": 1,
    })

    headers = {
        'X-API-KEY': api_key,
        'Content-Type': 'application/json'
    }

    papers = []
    seen_ids = set()

    for _ in range(3):
        try:
            response = requests.post(url, headers=headers, data=payload, timeout=20, allow_redirects=False)
            if response.status_code == 200:
                results = json.loads(response.text)
                for paper in results.get('organic', []):
                    link = paper.get("link", "")
                    match = re.search(r'arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d+)', link)
                    if match:
                        arxiv_id = match.group(1)
                        if arxiv_id in seen_ids:
                            continue
                        seen_ids.add(arxiv_id)
                        metadata = _fetch_arxiv_metadata(arxiv_id)
                        if metadata:
                            papers.append(metadata)
                        else:
                            papers.append({
                                "arxiv_id": arxiv_id,
                                "title": paper.get("title", ""),
                                "abstract": paper.get("snippet", ""),
                                "year": None,
                                "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
                                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                            })
                break
        except Exception as exc:
            warnings.warn(f"search_paper request failed ({type(exc).__name__}).")
            continue

    if not papers:
        return {
            "content": [{"type": "text", "text": f"No papers found for query: {query}"}]
        }

    result_text = json.dumps(papers, ensure_ascii=False, indent=2)
    return {
        "content": [{"type": "text", "text": f"Found {len(papers)} papers:\n{result_text}"}]
    }


@tool(
    "evaluate_paper_relevance",
    "Evaluate whether a paper is relevant to the user query based on title and abstract.",
    {
        "title": str,
        "abstract": str,
        "user_query": str,
    },
)
async def evaluate_paper_relevance(args):
    """Placeholder tool for paper relevance evaluation. Claude should use its own judgment."""
    title = args.get("title", "")
    abstract = args.get("abstract", "")
    user_query = args.get("user_query", "")

    return {
        "content": [{
            "type": "text",
            "text": f"Paper evaluation request received.\nTitle: {title}\nAbstract: {abstract[:500]}...\nQuery: {user_query}\n\nPlease use your judgment to evaluate this paper's relevance."
        }]
    }

async def main():
    load_dotenv(paths.root / ".env")
    paths.ensure()
    orchestrator = AgentOrchestrator(paths=paths, logger=setup_logger(paths.log_file))
    await orchestrator.run_literature([])


if __name__ == "__main__":
    asyncio.run(main())
