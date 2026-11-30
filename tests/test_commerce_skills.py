from app.services.commerce_skills import INTAKE, SALES, compact_pairs, discover


def test_workbench_exposes_only_role_skills():
    assert [s["key"] for s in discover("customer")] == [INTAKE.key]
    assert [s["key"] for s in discover("reviewer")] == [SALES.key]


def test_compaction_preserves_initial_evidence_and_complete_recent_pairs():
    steps = [{"tool": f"read-{i}", "observation": str(i)} for i in range(12)]
    assert compact_pairs(steps, 4) == {"steps": [steps[0], *steps[-3:]], "omitted": 8}
    assert compact_pairs(steps[:2], 2) == {"steps": steps[:2], "omitted": 0}
