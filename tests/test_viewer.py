"""The evidence service is a loopback presentation of a fixed catalog."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from threading import Thread, Lock
import unittest
from unittest.mock import patch

import numpy as np
from src.evidence import OUT, LocalSelector
from src.evidence_interactive import InteractiveSearch
from src.evidence_retrieval import Retriever, SentenceEncoder
from src.evidence_server import make_server


class ServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        benchmark, housing = [
            json.loads((OUT / file).read_text())
            for file in ("cards.json", "housing/cards.json")
        ]
        cls.search = InteractiveSearch(benchmark, housing)
        cls.server = make_server(0, cls.search)
        cls.thread = Thread(
            target=cls.server.serve_forever, kwargs={"poll_interval": 0.02}
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, path="/api/ask", verb="POST", body=None, **headers):
        conn = HTTPConnection(self.server.host, timeout=10)
        try:
            conn.request(
                verb, path, body, {"Content-Type": "application/json", **headers}
            )
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_website_manifest(self):
        status, data = self.request("/dashboard/demo.html?ask=1", "GET")
        self.assertEqual(status, 200)
        self.assertIn(b"freeForm", data)
        self.assertEqual(
            self.request("/outputs/validation/cloud/workers.zip", "GET")[0], 404
        )
        self.assertEqual(
            self.request("/data/evaluation/encoder/tokenizer.json", "GET")[0], 404
        )
        self.assertEqual(
            self.request("/dashboard/demo.html", "GET", Host="example.org")[0], 403
        )

    def test_requests(self):
        message = json.dumps(
            {
                "question": "How much did weather improve the ridge model's prediction error?"
            }
        )
        for headers, code in [
            ({"Content-Type": "text/plain"}, 415),
            ({"Origin": "http://other.invalid"}, 403),
            ({"Sec-Fetch-Site": "cross-site"}, 403),
            ({"Host": "localhost"}, 403),
            ({"Transfer-Encoding": "chunked"}, 400),
        ]:
            self.assertEqual(self.request(body=message, **headers)[0], code)
        for body, code in [
            ("x" * 4097, 413),
            ("{", 400),
            ('{"question":[]}', 400),
            (json.dumps({"question": "x" * 501}), 400),
        ]:
            self.assertEqual(self.request(body=body)[0], code)
        status, data = self.request(body=message, Origin="http://" + self.server.host)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["evidence"]["id"], "accuracy")

    def test_query_only_and_shared_encoder(self):
        encode = SentenceEncoder.encode
        seen = []

        def count(encoder, texts):
            seen.append(len(texts))
            return encode(encoder, texts)

        search = InteractiveSearch(
            self.search.collections["benchmark"],
            self.search.collections["housing"],
            mode="dense",
        )
        with patch.object(SentenceEncoder, "encode", count):
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(
                    pool.map(
                        lambda scope: search.ask(
                            "What did the project report about demand?", scope
                        ),
                        ["benchmark", "housing", "all"] * 2,
                    )
                )
        self.assertTrue(all(result["candidates"] for result in results))
        self.assertEqual(seen, [1] * 6)
        self.assertEqual(
            len({id(engine.encoder) for engine in search.engines.values()}), 1
        )

    def test_single_card_and_busy_selector(self):
        engine = Retriever([self.search.collections["all"][0]], mode="lexical", floor=0)
        self.assertEqual(
            len(engine.ranked((np.ones(1), np.ones(1)), "hybrid_margin")), 1
        )
        selector = LocalSelector.__new__(LocalSelector)
        selector.lock = Lock()
        with selector.lock, self.assertRaises(BlockingIOError):
            selector.select("question", [])
