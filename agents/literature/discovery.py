"""Paper discovery and source metadata."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from html import unescape
from pathlib import Path
from urllib.parse import urlsplit

import requests

from agents.modern_runtime import read_object, write_object


REPOSITORY = re.compile(r"https?://github\.com/([\w.-]+/[\w.-]+)", re.I)
ATOM = {"a": "http://www.w3.org/2005/Atom"}


def _get(url: str, **kwargs):
    response = requests.get(url, timeout=(15, 60), **kwargs)
    response.raise_for_status()
    return response


def _plain(value: str) -> str:
    return unescape(re.sub(r"<[^>]*>", " ", value or "")).strip()


def repository_links(*values: str) -> list[str]:
    return list(dict.fromkeys(
        "https://github.com/" + match.rstrip(".").removesuffix(".git")
        for value in values if value
        for match in REPOSITORY.findall(value)
    ))


def _arxiv_id(text: str) -> str | None:
    match = re.search(r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5})", text, re.I)
    return match.group(1) if match else None


def _crossref(source: dict, first: date, last: date):
    cursor = "*"
    rows = 100
    last_page = None
    while cursor:
        filters = [f"from-index-date:{first}", f"until-index-date:{last}"]
        filters.extend(source.get("filters", []))
        params = {
            "filter": ",".join(filters), "rows": rows, "cursor": cursor,
            "select": "DOI,title,container-title,relation,abstract,license,link,resource",
        }
        if source.get("query"):
            params["query"] = source["query"]
        if source.get("container_title"):
            params["query.container-title"] = source["container_title"]
        if source.get("mailto"):
            params["mailto"] = source["mailto"]
        message = _get("https://api.crossref.org/works", params=params).json()["message"]
        page = tuple(item.get("DOI") for item in message["items"])
        if page and page == last_page:
            raise ValueError("Crossref repeated a result page.")
        last_page = page
        for item in message["items"]:
            doi = item.get("DOI", "").lower()
            title = next(iter(item.get("title", [])), "")
            if not doi or not title:
                continue
            venues = item.get("container-title", [])
            if source.get("container_title") and not any(
                source["container_title"].casefold() in venue.casefold() for venue in venues
            ):
                continue
            relation = item.get("relation", {})
            preprints = [link.get("id", "") for link in relation.get("has-preprint", [])]
            abstract = _plain(item.get("abstract", ""))
            arxiv = next((value for link in (doi, *preprints) if (value := _arxiv_id(link))), None)
            pdf_url = f"https://arxiv.org/pdf/{arxiv}" if arxiv else None
            if not pdf_url and item.get("license"):
                pdf_url = next((
                    link.get("URL") for link in item.get("link", [])
                    if link.get("content-type") == "application/pdf" and link.get("URL", "").startswith("https://")
                ), None)
            yield {
                "title": _plain(title), "doi": doi, "arxiv_id": arxiv,
                "paper_url": f"https://doi.org/{doi}", "pdf_url": pdf_url,
                "conference": venues[0] if venues else "", "abstract": abstract,
                "repository_links": repository_links(abstract, item.get("resource", {}).get("primary", {}).get("URL", "")),
            }
        next_cursor = message.get("next-cursor")
        if len(message["items"]) < rows or not next_cursor:
            break
        cursor = next_cursor


def _arxiv(source: dict, first: date, last: date):
    start = 0
    size = 100
    query = f'({source["query"]}) AND submittedDate:[{first:%Y%m%d}0000 TO {last:%Y%m%d}2359]'
    while True:
        response = _get("https://export.arxiv.org/api/query", params={
            "search_query": query, "start": start, "max_results": size,
            "sortBy": "submittedDate", "sortOrder": "ascending",
        })
        entries = ET.fromstring(response.content).findall("a:entry", ATOM)
        for item in entries:
            arxiv = _arxiv_id(item.findtext("a:id", "", ATOM))
            if not arxiv:
                continue
            abstract = _plain(item.findtext("a:summary", "", ATOM))
            yield {
                "title": " ".join(item.findtext("a:title", "", ATOM).split()),
                "arxiv_id": arxiv, "paper_url": f"https://arxiv.org/abs/{arxiv}",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv}", "abstract": abstract,
                "repository_links": repository_links(abstract),
            }
        if len(entries) < size:
            break
        start += size


def _merge(papers: dict, paper: dict) -> None:
    aliases = {value for value in (paper.get("doi"), paper.get("arxiv_id")) if value}
    matches = [
        identifier for identifier, item in papers.items()
        if aliases.intersection({item.get("doi"), item.get("arxiv_id")})
    ]
    key = paper.get("doi") or f'arxiv:{paper["arxiv_id"]}'
    if matches:
        priority = {"evaluated": 2, "patch_ready": 1}
        key = max(matches, key=lambda name: priority.get(papers[name].get("status"), 0))
    saved = papers.setdefault(key, {"status": "waiting_for_source"})
    links = saved.get("repository_links", []) + paper.get("repository_links", [])
    for duplicate in matches:
        if duplicate == key:
            continue
        other = papers.pop(duplicate)
        links.extend(other.get("repository_links", []))
        for field, value in other.items():
            saved.setdefault(field, value)
    saved.update({key: value for key, value in paper.items() if value and key != "repository_links"})
    saved["repository_links"] = list(dict.fromkeys(links))


def discover(config: dict, state_path: Path, *, through: date | None = None) -> tuple[dict, dict]:
    through = through or date.today()
    state = read_object(state_path) if state_path.exists() else {"sources": {}, "papers": {}}
    errors = {}
    for source in config["sources"]:
        name = source["name"]
        previous = state["sources"].get(name)
        first = (date.fromisoformat(previous) - timedelta(days=config.get("overlap_days", 3))
                 if previous else through - timedelta(days=config.get("initial_days", 31)))
        collector = {"crossref": _crossref, "arxiv": _arxiv}[source["type"]]
        try:
            for paper in collector(source, first, through):
                _merge(state["papers"], paper)
        except (requests.RequestException, ET.ParseError, ValueError, KeyError) as exc:
            errors[name] = str(exc)
        else:
            state["sources"][name] = through.isoformat()
        write_object(state_path, state)
    return state, errors


def download_pdf(url: str, destination: Path) -> Path | None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return None
    if destination.exists():
        return destination
    with _get(url, stream=True) as result:
        chunks = bytearray()
        for chunk in result.iter_content(65536):
            chunks.extend(chunk)
            if len(chunks) > 20 * 1024 * 1024:
                return None
    if not chunks.startswith(b"%PDF-"):
        return None
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(chunks)
    temporary.replace(destination)
    return destination


def pdf_excerpt(path: Path) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages[:6])[:12000]
    except PdfReadError:
        return ""


def source_license(path: Path) -> str | None:
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING"):
        file = path / name
        if file.is_file():
            text = file.read_text(encoding="utf-8", errors="replace")[:2500].lower()
            for phrase, identifier in (
                ("apache license", "Apache-2.0"),
                ("mit license", "MIT"),
                ("redistribution and use in source and binary forms", "BSD"),
                ("gnu general public license", "GPL"),
                ("mozilla public license", "MPL-2.0"),
            ):
                if phrase in text:
                    return identifier
    return None
