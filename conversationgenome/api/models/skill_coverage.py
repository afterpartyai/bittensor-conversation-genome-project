from typing import Dict, List

from pydantic import BaseModel


class SectionMapEntry(BaseModel):
    section_id: str
    title: str
    description: str


class SectionMapResult(BaseModel):
    sections: List[SectionMapEntry]
    success: bool


class SectionTestCase(BaseModel):
    name: str
    description: str
    assertion: str


class SectionTestsResult(BaseModel):
    section_tests: Dict[str, List[SectionTestCase]]
    success: bool


class SkillBundleResult(BaseModel):
    skill: str
    # No longer part of the miner output: validators never scored it, and
    # gamed responses sent a constant string. Kept optional so older callers
    # that still pass it don't break.
    tdd_plan: str = ""
    section_tests: Dict[str, List[SectionTestCase]]
    success: bool


class SkillCoverageMetadata(BaseModel):
    sections: List[SectionMapEntry]
    section_vectors: Dict[str, List[float]]


class AssertionVerdict(BaseModel):
    # Validator-assigned test id ("t0", "t1", ...), never the miner-supplied
    # test name: names are miner-controlled and need not be unique, so keying
    # verdicts by name let one verdict apply to several tests.
    id: str
    correct: bool
    reason: str = ""


class AssertionJudgeResult(BaseModel):
    verdicts: List[AssertionVerdict]
    success: bool
