"""Fetch text from public policy releases marked KOGL Type 1."""

import html
import json
import re

from bs4 import BeautifulSoup
import requests

from rag.store import DOCUMENTS

BASE_URL = "https://www.korea.kr/"
COPYRIGHT_URL = BASE_URL + "guide/copyRight.do"
SOURCES = {
    "youth-savings": ("news/policyNewsView.do", "148963836", "대한민국 정책브리핑"),
    "child-allowance": ("news/policyNewsView.do", "148963373", "대한민국 정책브리핑"),
    "child-care": ("briefing/policyBriefingView.do", "148958189", "대한민국 정책브리핑"),
    "culture-card": ("news/policyNewsView.do", "148958946", "대한민국 정책브리핑"),
    "employment": ("news/policyNewsView.do", "148959695", "대한민국 정책브리핑"),
    "food-voucher": ("news/policyNewsView.do", "148961482", "대한민국 정책브리핑"),
    "youth-rent": ("news/policyNewsView.do", "148961039", "대한민국 정책브리핑"),
    "basic-pension": ("news/policyNewsView.do", "148957428", "대한민국 정책브리핑"),
    "disability-pension": ("news/policyNewsView.do", "148957512", "대한민국 정책브리핑"),
    "senior-jobs": ("news/policyNewsView.do", "148958935", "대한민국 정책브리핑"),
}


def collect():
    documents = []
    with requests.Session() as session:
        for slug, (path, news_id, publisher) in SOURCES.items():
            url = f"{BASE_URL}{path}?newsId={news_id}"
            response = session.get(url, timeout=20)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
            license_mark = soup.select_one('.article_footer img[src$="open_type_01.png"]')
            body = soup.select_one(".article_body .view_cont")
            title_tag = soup.select_one('meta[property="og:title"]')
            if not (license_mark and body and title_tag):
                raise ValueError(f"공공누리 제1유형 또는 문서 본문을 확인할 수 없습니다. {url}")
            for element in body.select(
                'script, style, figure, img, iframe, video, .photo, .imageWrap, a[href^="mailto:"]'
            ):
                element.decompose()
            for line_break in body.select("br"):
                line_break.replace_with("\n")
            for block in body.select("p, div, li, h2, h3, tr"):
                block.append("\n")
            lines = (re.sub(r"\s+", " ", line).strip() for line in body.get_text().splitlines())
            text = "\n".join(line for line in lines if line)
            if len(text) < 150:
                raise ValueError(f"문서 본문이 너무 짧습니다. {url}")
            date_tag = soup.select_one('meta[property="article:published_time"]')
            published_at = date_tag["content"][:10] if date_tag else ""
            if not published_at:
                head = soup.select_one(".article_head")
                date = re.search(r"\d{4}\.\d{2}\.\d{2}", head.get_text(" ") if head else "")
                published_at = date.group().replace(".", "-") if date else ""
            title = " ".join(html.unescape(title_tag["content"]).split())
            documents.append({
                "id": slug,
                "title": title,
                "publisher": publisher,
                "published_at": published_at,
                "url": url,
                "license": "공공누리 제1유형",
                "license_url": COPYRIGHT_URL,
                "text": text,
            })
            print(f"{slug}  {published_at}  {len(text):,}자  {title}", flush=True)
    DOCUMENTS.parent.mkdir(parents=True, exist_ok=True)
    temporary = DOCUMENTS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(documents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(DOCUMENTS)


if __name__ == "__main__":
    collect()
