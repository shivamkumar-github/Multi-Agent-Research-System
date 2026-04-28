from bs4 import BeautifulSoup

from app.tools.scraper import choose_content_node, clean_text, extract_readable_text, remove_boilerplate


def test_clean_text_collapses_whitespace():
    assert clean_text("hello\n\n   world") == "hello world"


def test_extract_readable_text_ignores_nav_boilerplate():
    html = """
    <html>
      <body>
        <nav><p>Home Pricing Login</p></nav>
        <article>
          <h1>Useful Article</h1>
          <p>This is a detailed paragraph with enough content to be retained by the extractor.</p>
          <p>This is another useful paragraph with research-relevant information for the reader.</p>
        </article>
      </body>
    </html>
    """
    soup = BeautifulSoup(html, "lxml")
    remove_boilerplate(soup)
    text = extract_readable_text(choose_content_node(soup))

    assert "Useful Article" in text
    assert "Home Pricing Login" not in text
