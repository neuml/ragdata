import bz2
import tempfile
import unittest
from pathlib import Path

from ragdata.wikipedia.views import Reader


class TestWikipediaViews(unittest.TestCase):
    def test_exclude_non_articles_before_aggregation(self):
        titles = ["Roman_Empire", "Roman_Empire", "Talk_radio", "Main_Page", "Special:Search", "Category:History", "Talk:Rome", "-"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pageviews.bz2"
            with bz2.open(path, "wt", encoding="utf-8") as output:
                for title in titles:
                    output.write(f"en.wikipedia {title} 1 desktop 10 A10\n")

            pages = {}
            Reader().process(path, pages, "en.wikipedia")

        self.assertEqual(pages, {"roman_empire": 20, "talk_radio": 10})
