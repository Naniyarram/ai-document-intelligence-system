"""Run from a copy of the repo with the demo overlay applied, or via docker exec."""
import unittest

from src import jobs, providers
from src.extraction.structured import extract
from pipeline import DocumentPipeline


class DemoRules(unittest.TestCase):
    def test_bundled_file(self):
        jobs.validate_file(jobs.SAMPLE.name, jobs.SAMPLE.read_bytes())

    def test_altered_or_renamed_document(self):
        data = jobs.SAMPLE.read_bytes()
        for name, payload in [("other.txt", data), (jobs.SAMPLE.name, data + b"\n")]:
            with self.assertRaises(ValueError):
                jobs.validate_file(name, payload)

    def test_ingestion_closed(self):
        for ingest in (jobs.register, jobs.submit):
            with self.assertRaises(PermissionError):
                ingest("visitor", jobs.SAMPLE.name, jobs.SAMPLE.read_bytes())

    def test_no_remote_providers(self):
        for vision in (True, False):
            client = providers.provider(vision)
            self.assertFalse(client.enabled or client.key)
            with self.assertRaises(providers.ProviderError):
                client.complete([])
        with self.assertRaises(providers.ProviderError):
            providers.describe(b"")

    def test_local_answer(self):
        pipe = DocumentPipeline()
        source = {"text": "The fixed fee is $84,200.00.",
                  "metadata": {"page_number": 5, "source_file": jobs.SAMPLE.name}}
        response = pipe.llm.answer("What is the fixed fee?", [source])
        self.assertEqual(response["model"], "local-fallback")
        self.assertEqual(response["reason"], "disabled")
        self.assertIn("84,200", response["answer"])

    def test_agreement_fields(self):
        pipe = DocumentPipeline()
        pages = pipe.loader.load(str(jobs.SAMPLE))
        chunks = pipe.chunker.chunk(pages)
        record = extract("contract", chunks)
        self.assertEqual(record["fields"]["total"], "84200.00")
        self.assertEqual(record["evidence"]["total"][0]["page"], 5)


if __name__ == "__main__":
    unittest.main()
