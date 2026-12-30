from urllib.parse import urljoin, urlparse
import html2text
from playwright.sync_api import sync_playwright

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
OUTPUT_FILE = "tnau_paddy_schemes.md"


def _html_to_md(converter: html2text.HTML2Text, html: str) -> str:
    md = converter.handle(html)
    lines = [line.rstrip() for line in md.splitlines()]
    cleaned = "\n".join(lines)
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned.strip()


def _clean_frame_html(frame) -> tuple[str, str, list[str]]:
    return frame.evaluate(
        """() => {
            const removeSelectors = ["script", "style", "nav", "footer", "header", "noscript"];
            for (const sel of removeSelectors) {
                document.querySelectorAll(sel).forEach((el) => el.remove());
            }
            const links = Array.from(document.querySelectorAll("a[href]"))
                .map((a) => a.getAttribute("href"))
                .filter(Boolean);
            const textLen = (document.body?.innerText || "").trim().length;
            const html = document.body ? document.body.innerHTML : "";
            return [document.title || "", html, links, String(textLen)];
        }"""
    )[:3]


def scrape_tnau_schemes(url: str = URL, output_path: str = OUTPUT_FILE) -> str:
    converter = html2text.HTML2Text()
    converter.ignore_links = False
    converter.ignore_images = True
    converter.body_width = 0

    sections: list[str] = []
    discovered_links: list[str] = []
    base_host = urlparse(url).netloc

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = context.new_page()
        page.set_default_timeout(30000)

        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_timeout(1500)

        for idx, frame in enumerate(page.frames):
            try:
                title, html, links = _clean_frame_html(frame)
                md = _html_to_md(converter, html)
                if len(md) > 120:
                    sections.append(f"## Frame {idx}: {title or frame.url}\n\n{md}")
                for href in links:
                    full = urljoin(frame.url or url, href)
                    parsed = urlparse(full)
                    if parsed.netloc == base_host and full.endswith(".html") and full != url:
                        if full not in discovered_links:
                            discovered_links.append(full)
            except Exception:
                continue

        # If Schemes.html is mostly a hub/index page, fetch linked scheme pages too
        if sum(len(s) for s in sections) < 1500 and discovered_links:
            for link in discovered_links[:15]:
                try:
                    page.goto(link, wait_until="domcontentloaded")
                    page.wait_for_timeout(1000)
                    title, html, _ = _clean_frame_html(page.main_frame)
                    md = _html_to_md(converter, html)
                    if len(md) > 200:
                        sections.append(f"## {title or link}\n\n**Source:** {link}\n\n{md}")
                except Exception:
                    continue

        browser.close()

    header = (
        "# Tamil Nadu Agriculture (Paddy) Schemes - TNAU Agritech Portal\n\n"
        f"**Source:** {url}\n\n---\n\n"
    )
    body = "\n\n---\n\n".join(sections) if sections else "_No scheme body content extracted._"
    final_md = header + body + "\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_md)

    print(f"Saved {len(sections)} sections to {output_path} ({len(final_md)} chars).")
    return final_md


if __name__ == "__main__":
    scrape_tnau_schemes()