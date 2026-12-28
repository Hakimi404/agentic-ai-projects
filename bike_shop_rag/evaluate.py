"""How often does each search find the right paragraph? Needs no language model.

python -m bike_shop_rag.evaluate
"""

from bike_shop_rag.search import Index, load_chunks

# Written before the first run, with other words than the documents where possible
QUESTIONS = [
    ("How much is an e-bike for one day?", "Prices"),
    ("Do I get a discount for a whole week?", "Prices"),
    ("How much money do I have to leave as security?", "Deposit"),
    ("What happens if I return the bike too late?", "Late return"),
    ("Do I need my passport?", "Documents"),
    ("Can my 16 year old son rent an e-bike?", "Documents"),
    ("I am ill, can I cancel my booking?", "Cancelling"),
    ("What do you check in an inspection?", "Inspection"),
    ("My tire is flat, how long does the repair take?", "Flat tyre"),
    ("Fixing a puncture in the rear wheel", "Flat tyre"),
    ("How should I store my battery when it is cold?", "E-bike battery"),
    ("Is a worn chain covered by the guarantee?", "Warranty"),
    ("Can I leave my bike with you over the winter?", "Winter storage"),
    ("Are you open on Sunday?", "Opening hours"),
    ("When do you close on Saturdays?", "Opening hours"),
    ("Can I try a cargo bike before I buy it?", "Test ride"),
    ("Do you buy used bikes?", "Trade-in"),
    ("Can I pay monthly?", "Paying in parts"),
    ("Is financing possible?", "Paying in parts"),
    ("Do you have something to transport my two kids?", "Child seats and trailers"),
]


def hits(index, method, limit):
    return sum(title in [c.title for c in index.search(question, limit, method)] for question, title in QUESTIONS)


def mean_reciprocal_rank(index, method):
    """1 if the right paragraph always comes first, 0.5 if it always comes second, and so on."""
    total = 0
    for question, title in QUESTIONS:
        titles = [c.title for c in index.search(question, len(index.chunks), method)]
        total += 1 / (titles.index(title) + 1) if title in titles else 0
    return total / len(QUESTIONS)


if __name__ == "__main__":
    index = Index(load_chunks())
    print("{0} questions, {1} paragraphs\n{2:10} {3:>6} {4:>6} {5:>6}".format(
        len(QUESTIONS), len(index.chunks), "search", "top 1", "top 3", "MRR"))
    for method in ("keyword", "vector", "diverse", "hybrid"):
        print("{0:10} {1:6} {2:6} {3:6.2f}".format(
            method, hits(index, method, 1), hits(index, method, 3), mean_reciprocal_rank(index, method)))
    print("\nNot in the top 3 of the hybrid search:")
    for question, title in QUESTIONS:
        if title not in [c.title for c in index.search(question)]:
            print("  {0} (expected: {1})".format(question, title))
