"""Bundle offline search terms from the published research pages."""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from html.parser import HTMLParser
import json
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "dashboard"
PAGES = ("index", "datasets", "methods", "technology", "demo")


class Sections(HTMLParser):
    """Capture each marked section, including text in its nested subsections."""
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.depth = 0
        self.in_heading = False
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "data-search" in attrs:
            assert not self.depth and tag == "section"
            self.url = self.page + "#" + attrs["id"]
            self.title = attrs["data-search"]
            self.words = {}
            self.depth = 1
        elif self.depth and tag == "section":
            self.depth += 1
        if tag == "h2":
            self.in_heading = True

    def handle_endtag(self, tag):
        if tag == "h2":
            self.in_heading = False
        if self.depth and tag == "section":
            self.depth -= 1
            if not self.depth:
                assert self.title, self.url
                self.rows.append([self.url, self.title, " ".join(self.words)])

    def handle_data(self, data):
        if not self.depth:
            return
        if self.in_heading and not self.title:
            self.title = data.strip()
        for word in data.lower().split():
            self.words[word] = None


def index_rows(site=SITE):
    rows = []
    for page in PAGES:
        parser = Sections(page + ".html")
        parser.feed((site / parser.page).read_text())
        assert not parser.depth and parser.rows, page
        rows.extend(parser.rows)
    rows.extend([
        ["demo.html#comparisons", "Study comparisons and results tables", "research lab csv downloads intervals"],
        ["demo.html#evidence", "Search the evidence behind a claim", "evidence cards research lab qwen"],
        ["demo.html#audit", "Settlement audit", "provenance graph research lab"],
    ])
    return rows


if __name__ == "__main__":
    data = index_rows()
    (SITE / "data/sections.js").write_text("window.GRID_INDEX=" + json.dumps(data, ensure_ascii=False, indent=1) + ";\n")
    print(f"Indexed {len(data)} research sections for local search.")
