"""한국어 명령을 층별 누르기, 대기, 거절, 확인 질문 중 하나로 나눈다."""

from dataclasses import dataclass
import re


PRESS_VERBS = ("눌러", "선택", "찍어", "작동")
WAIT_MARKERS = ("누르지", "대기", "움직이지", "정지해", "정지", "멈추", "하지마")
FLOORS = (1, 2, 3, 4, 5)
FLOOR_MARKERS = {
    1: ("1층", "일층"),
    2: ("2층", "이층"),
    3: ("3층", "삼층", "세번째", "셋째"),
    4: ("4층", "사층"),
    5: ("5층", "오층"),
}
ABSENT_FLOOR_MARKERS = (
    "6층",
    "7층",
    "8층",
    "9층",
    "육층",
    "칠층",
    "팔층",
    "구층",
)


@dataclass(frozen=True)
class Intent:
    action: str
    reason: str
    nlu_ms: float = 0.0

    @property
    def floor(self) -> int | None:
        if not self.action.startswith("press_"):
            return None
        floor = int(self.action.split("_", 1)[1])
        if floor not in FLOORS:
            return None
        return floor


def normalize(text: str) -> str:
    compact = re.sub(r"\s+", "", text.strip().lower())
    for source, target in (
        ("일층", "1층"),
        ("이층", "2층"),
        ("삼층", "3층"),
        ("사층", "4층"),
        ("오층", "5층"),
        ("육층", "6층"),
        ("칠층", "7층"),
        ("팔층", "8층"),
        ("구층", "9층"),
    ):
        compact = compact.replace(source, target)
    return compact


def _mentioned_floors(compact: str) -> list[int]:
    found = []
    for floor, markers in FLOOR_MARKERS.items():
        if any(marker in compact for marker in markers):
            found.append(floor)
    return found


def classify_command(text: str) -> Intent:
    """장면의 1–5층 버튼 중 문장에 적힌 층을 누르고, 없는 층은 거절한다."""
    compact = normalize(text)
    if any(marker in compact for marker in WAIT_MARKERS):
        return Intent("wait", "대기 또는 금지 명령이므로 팔을 움직이지 않음")

    present = _mentioned_floors(compact)
    absent = [marker for marker in ABSENT_FLOOR_MARKERS if marker in compact]
    if absent and not present:
        floors = ", ".join(absent)
        return Intent("reject", f"장면에 없는 버튼({floors})이라 수행하지 않음")
    if len(present) > 1 or (present and absent):
        return Intent("ask", "층이 둘 이상 있어 어떤 버튼인지 확인이 필요함")

    has_verb = any(verb in compact for verb in PRESS_VERBS)
    if len(present) == 1 and has_verb:
        floor = present[0]
        return Intent(f"press_{floor}", f"{floor}층 버튼을 누르는 명령")
    if len(present) == 1:
        return Intent("ask", f"{present[0]}층은 지정됐지만 누를지 대기할지 동사가 없음")
    if has_verb:
        return Intent("ask", "버튼을 누르라는 동사는 있으나 층수가 없음")
    return Intent("ask", "버튼 작업으로 해석되지 않음")
