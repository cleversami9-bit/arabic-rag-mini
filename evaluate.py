"""Retrieval check: does the right document come back for a known question?"""
from rag import Retriever

CASES = [
    ("فين مدينة العقبة", "aqaba"),
    ("كم تبعد العقبة عن عمان", "aqaba"),
    ("ايه هو RAG", "rag"),
    ("ازاي اسعر حقيبة خرز", "beads"),
    ("هل المساعد بيطلب موافقة قبل الفلوس", "instinct"),
]


def main() -> None:
    retriever = Retriever()
    hits = 0
    for question, expected in CASES:
        top = retriever.search(question, k=1)
        got = top[0].doc if top else "-"
        ok = got == expected
        hits += ok
        print(f"{'PASS' if ok else 'FAIL'}  {question!r:45} expected={expected:9} got={got}")
    print(f"\nhit rate: {hits}/{len(CASES)} = {hits / len(CASES):.0%}")


if __name__ == "__main__":
    main()
