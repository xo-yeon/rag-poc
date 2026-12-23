import argparse
import io
import json
from http.cookiejar import CookieJar
from pathlib import Path
import re
from urllib.parse import urlencode, urljoin
from urllib.request import HTTPCookieProcessor, Request, build_opener
from zipfile import ZipFile

CORPUS = Path(__file__).resolve().parent / "data" / "public"

RDA_PAGE = "https://www.nics.go.kr/food/kfi/fct/fctIntro/openApiLink"
RDA_NOTICE = "https://www.nics.go.kr/food/kfi/notice/view?bbsSnn=41"
ARTICLES = (
    ("dietary-guidelines-2021.txt", "한국인을 위한 식생활지침", "문화체육관광부 정책브리핑",
     "2021-04-14", "https://www.korea.kr/news/policyNewsView.do?newsId=148886239"),
)
NUTRIENT_PAGE = "https://www.korea.kr/briefing/pressReleaseView.do?newsId=156737581"
NUTRIENT_PDF = "https://www.korea.kr/common/download.do?fileId=198315947&tblKey=GMN"


def read(opener, url, *, post=None, referer=None):
    headers = {"User-Agent": "NutritionPublicDataPoC/1.0"}
    if referer:
        headers["Referer"] = referer
    with opener.open(Request(url, data=post, headers=headers), timeout=60) as response:
        data = response.read(30 * 1024 * 1024 + 1)
    if len(data) > 30 * 1024 * 1024:
        raise ValueError("공개 파일이 30MB 한도를 넘었습니다")
    return data


def save(directory, filename, data, *, title, publisher, edition, url, **extra):
    file = directory / filename
    file.write_bytes(data)
    metadata = {"title": title, "publisher": publisher, "edition": edition,
                "url": url, "license": "공공누리 제1유형 (출처표시)", **extra}
    file.with_suffix(file.suffix + ".source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{filename}  {len(data):,} bytes")


def article_text(raw):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")
    body = soup.select_one(".article_body .view_cont")
    if body is None:
        raise ValueError("정책브리핑 본문을 찾지 못했습니다")
    for node in body.select("script, style, figure, img, iframe, video, audio, .img, .caption"):
        node.decompose()
    for node in body.select("br"):
        node.replace_with("\n")
    for node in body.find_all(["p", "div", "li", "h2", "h3", "tr"]):
        node.append("\n")
    text = "\n".join(line.strip() for line in body.get_text().splitlines() if line.strip())
    if len(text) < 200:
        raise ValueError("다운로드한 본문이 예상보다 짧습니다")
    return (text + "\n").encode()


def workbook(opener, occupation):
    page = read(opener, RDA_PAGE).decode()
    match = re.search(r'\$\.fileDownload\("([^"]+downloadImg\.do[^"]*)"', page)
    if match is None:
        raise ValueError("농식품올바로 엑셀 다운로드 주소를 찾지 못했습니다")
    payload = urlencode({"gubun": "EXCEL", "usepurps": "704009", "occpgrupp": occupation,
                         "usepurpsEtc": "", "occpgruppEtc": ""}).encode()
    data = read(opener, urljoin(RDA_PAGE, match.group(1)), post=payload, referer=RDA_PAGE)
    with ZipFile(io.BytesIO(data)) as archive:
        if "xl/workbook.xml" not in archive.namelist():
            raise ValueError("공식 다운로드가 엑셀 형식이 아닙니다")
    return data


def main():
    parser = argparse.ArgumentParser(description="재사용이 허용된 공식 영양·건강 공개자료를 받습니다.")
    parser.add_argument("--directory", type=Path, default=CORPUS)
    parser.add_argument("--rda-occupation", default="704020",
                        help="공식 다운로드 폼 분류 코드. 기본값은 공개 다운로드 일반인입니다.")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    failed = False
    for filename, title, publisher, edition, url in ARTICLES:
        try:
            save(args.directory, filename, article_text(read(opener, url)),
                 title=title, publisher=publisher, edition=edition, url=url)
        except Exception as error:
            failed = True
            print(f"{filename}  {type(error).__name__}: {error}")
    try:
        # The press-release license covers its text. The web body embeds a document viewer.
        from pypdf import PdfReader

        doc = PdfReader(io.BytesIO(read(opener, NUTRIENT_PDF, referer=NUTRIENT_PAGE)))
        body = "\n\n".join(
            f"[원본 {number}페이지]\n{text.strip()}"
            for number, page in enumerate(doc.pages, 1)
            if (text := page.extract_text())
        )
        if len(body) < 200:
            raise ValueError("공식 보도자료에서 텍스트를 읽지 못했습니다")
        save(args.directory, "nutrient-reference-2025.txt", body.encode(),
             title="2025 한국인 영양소 섭취기준 개정 보도자료", publisher="보건복지부",
             edition="2025-12-31", url=NUTRIENT_PAGE, original_attachment=NUTRIENT_PDF)
    except Exception as error:
        failed = True
        print(f"nutrient-reference-2025.txt  {type(error).__name__}: {error}")
    try:
        save(args.directory, "rda-food-composition-10.4.xlsx", workbook(opener, args.rda_occupation),
             title="국가표준식품성분 DB 10.4", publisher="농촌진흥청", edition="2026 · 10.4",
             url=RDA_NOTICE, standard_basis="가식부 100 g", unit_row=True,
             sheets=["국가표준식품성분 Database 10.4"], food_code_sheet="부록1)식품코드 연계표")
    except Exception as error:
        failed = True
        print(f"국가표준식품성분 DB 10.4  {type(error).__name__}: {error}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
