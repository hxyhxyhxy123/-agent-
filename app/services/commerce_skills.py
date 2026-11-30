"""Versioned, inspectable contracts shared by the gateway and the workflow UI."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Skill:
    key: str
    role: str
    trigger: str
    tools: tuple[str, ...]
    evidence: str


INTAKE = Skill(
    "return-intake/v1",
    "customer",
    "已签收订单申请退货",
    ("lookup", "policy", "draft"),
    "订单归属、签收状态与人工审核工单",
)
SALES = Skill(
    "sales-breakdown/v1",
    "reviewer",
    "按品类或订单状态核对经营数字",
    ("analytics/sales",),
    "订单金额含取消订单，分组返回订单笔数、金额和依据单号",
)


def discover(role):
    return [asdict(skill) for skill in (INTAKE, SALES) if skill.role == role]


def compact_pairs(pairs, limit=8):
    """Preserve complete action/observation pairs, the initial evidence and recent tail."""
    if limit < 2:
        raise ValueError("limit must preserve first and last observations")
    if len(pairs) <= limit:
        return {"steps": pairs, "omitted": 0}
    return {"steps": [pairs[0], *pairs[-(limit - 1) :]], "omitted": len(pairs) - limit}
