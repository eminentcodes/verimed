from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from verimed.agent import VeriMedAgent
from verimed.clinical import ClinicalExtractor, split_sentences
from verimed.config import Settings
from verimed.dataset import demo_notes
from verimed.reader import RuleReader
from verimed.sources import Source, SourceRegistry
from verimed.store import open_graph
from verimed.vector import VectorIndex


class ExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = ClinicalExtractor()

    def test_sentence_split(self) -> None:
        sentences = split_sentences(
            "Fluconazole inhibits CYP2C9. Warfarin is metabolized by CYP2C9."
        )
        self.assertGreaterEqual(len(sentences), 2)

    def test_question_terms(self) -> None:
        terms = self.extractor.extract_terms(
            "Does fluconazole interact with warfarin via CYP2C9?"
        )
        by_name = {term.name.lower(): term for term in terms}
        self.assertIn("fluconazole", by_name)
        self.assertEqual(by_name["fluconazole"].type, "Drug")
        self.assertIn("warfarin", by_name)
        self.assertIn("cyp2c9", by_name)
        self.assertEqual(by_name["cyp2c9"].type, "Enzyme")

    def test_document_relations(self) -> None:
        text = (
            "Fluconazole is a potent inhibitor of CYP2C9. "
            "Warfarin is primarily metabolized by CYP2C9."
        )
        document = self.extractor.extract_document(text, source_id="TEST:1")
        relation_types = {relation.type for relation in document.extraction.relations}
        self.assertIn("INHIBITS", relation_types)
        self.assertIn("METABOLIZED_BY", relation_types)
        self.assertTrue(
            all(
                all(evidence.source_id == "TEST:1" for evidence in relation.evidence)
                for relation in document.extraction.relations
            )
        )


class AgentIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self.tmp.name)
        self.cfg = Settings(
            store="local",
            kuzu_path=tmp_path / "graph.kuzu",
            allow_local_fallback=True,
            reader="rule",
        )
        self.handle = await open_graph(self.cfg)
        self.extractor = ClinicalExtractor()
        self.sources = SourceRegistry(tmp_path / "sources.json")
        for note in demo_notes():
            document = self.extractor.extract_document(
                note["text"], source_id=note["source_id"], event_time=note["event_time"]
            )
            await self.handle.graph.insert.text(
                note["text"],
                source_id=note["source_id"],
                event_time=note["event_time"],
                metadata={"kind": "demo", "title": note["title"]},
                facts=document.extraction,
            )
            self.sources.register(
                Source(
                    source_id=note["source_id"],
                    pubid=None,
                    title=note["title"],
                    text=note["text"],
                    demo=True,
                    event_time=note["event_time"],
                )
            )
        self.agent = VeriMedAgent(
            self.handle.graph,
            self.extractor,
            self.sources,
            VectorIndex(self.cfg),
            cfg=self.cfg,
            reader=RuleReader(cfg=self.cfg),
        )

    async def asyncTearDown(self) -> None:
        await self.handle.graph.close()
        self.tmp.cleanup()

    async def test_multihop_interaction_path(self) -> None:
        result = await self.agent.answer(
            "Does fluconazole interact with warfarin via CYP2C9?"
        )
        self.assertEqual(result["status"], "VERIFIED")
        self.assertEqual(result["verdict"], "yes")
        path_text = " ".join(path.get("text", "") for path in result["paths"])
        self.assertIn("INHIBITS", path_text)
        self.assertIn("METABOLIZED_BY", path_text)
        source_ids = {source["source_id"] for source in result["sources"]}
        self.assertIn("DEMO:INTERACTION-001", source_ids)
        self.assertGreaterEqual(len(result["graph"]["edges"]), 2)

    async def test_refuses_unknown_drug(self) -> None:
        result = await self.agent.answer("Does zorblaximab improve outcomes in sepsis?")
        self.assertEqual(result["status"], "REFUSED_MISSING_EVIDENCE")
        self.assertEqual(result["verdict"], "insufficient")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["usage"]["total_tokens"], 0)

    async def test_eval_scope_excludes_demo_notes(self) -> None:
        eval_agent = VeriMedAgent(
            self.handle.graph,
            self.extractor,
            self.sources,
            VectorIndex(self.cfg),
            cfg=self.cfg,
            reader=RuleReader(cfg=self.cfg),
            allow_demo=False,
        )
        result = await eval_agent.answer(
            "Does fluconazole interact with warfarin via CYP2C9?"
        )
        source_ids = {source["source_id"] for source in result["sources"]}
        self.assertFalse(any(source_id.startswith("DEMO:") for source_id in source_ids))

    async def test_historical_filter_hides_2025_guideline(self) -> None:
        before = await self.agent.answer(
            "Does apixaban reduce major bleeding compared with warfarin?",
            as_of="2024-12-31",
        )
        source_ids = {source["source_id"] for source in before["sources"]}
        self.assertNotIn("DEMO:GUIDELINE-2025", source_ids)


if __name__ == "__main__":
    unittest.main()
