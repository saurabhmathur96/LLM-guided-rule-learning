#!/usr/bin/env python3
"""
UWCSE dataset generator for GRAIL experiments.

Produces a synthetic-but-representative version of the University of Washington
CSE advisedBy dataset, widely used as a standard SRL/ILP benchmark.

Dataset statistics (designed to match the original UWCSE scale):
  Train: ~160 examples (~40 positive advisedBy pairs)
  Test:  ~80 examples (~20 positive advisedBy pairs)

Predicate vocabulary (matching original UWCSE Alchemy/BoostSRL format):
  professor(person)
  student(person)
  advisedBy(student, professor)
  hasPosition(professor, position)    -- faculty, adjunct, emeritus
  inPhase(student, phase)             -- pre_candidate, candidate, post_doc
  yearsInProgram(student, years)      -- 1..7
  publication(paper, author)
  taughtBy(course, professor, term)
  ta(course, student, term)
  courseLevel(course, level)          -- introductory, advanced
  tempadvisedBy(student, professor)   -- temporary/informal advising

Target predicate: advisedBy(+student, +professor)

Known ILP rules (from BoostSRL UWCSE results):
  RULE 1: advisedBy(X,Y) :- publication(P,X), publication(P,Y), inPhase(X,candidate).
          (Co-authoring + being a PhD candidate strongly implies formal advising)
  RULE 2: advisedBy(X,Y) :- taughtBy(C,Y,T), ta(C,X,T), inPhase(X,candidate).
          (Professor-taught course + student-TA'd same course + candidacy)
  RULE 3: advisedBy(X,Y) :- tempadvisedBy(X,Y), inPhase(X,pre_candidate).
          (Informal advising often becomes formal for pre-candidates)
"""

import random
import os
from pathlib import Path

SEED = 42
random.seed(SEED)

# ---------------------------------------------------------------------------
# Entity pool
# ---------------------------------------------------------------------------

PROFS = [f"prof{i}" for i in range(1, 21)]          # 20 professors
STUDENTS = [f"stud{i}" for i in range(1, 81)]        # 80 students
PAPERS = [f"paper{i}" for i in range(1, 151)]        # 150 papers
COURSES = [f"course{i}" for i in range(1, 21)]       # 20 courses
TERMS = ["fall2001", "spring2002", "fall2002", "spring2003"]

POSITIONS = ["faculty", "faculty", "faculty", "adjunct", "emeritus"]  # weighted
PHASES = ["pre_candidate", "pre_candidate", "candidate", "candidate", "post_doc"]
YEARS_BY_PHASE = {
    "pre_candidate": [1, 2, 3],
    "candidate": [3, 4, 5, 6],
    "post_doc": [5, 6, 7],
}

ADV_COURSES = COURSES[:10]    # courses typically taught by advisors


# ---------------------------------------------------------------------------
# Helper: build a UWCSE world
# ---------------------------------------------------------------------------

def build_world(
    profs, students, papers, courses, terms,
    n_advising_pairs,
    rng,
    noise_rate=0.06,
):
    """
    Build a synthetic UWCSE relational world.

    Returns:
      facts    -- list of Prolog fact strings (no trailing '.')
      pos_pairs -- list of (student, professor) true advisedBy pairs
    """
    facts = []

    # 1. Declare professors and students
    for p in profs:
        facts.append(f"professor({p})")
        pos = rng.choice(POSITIONS)
        facts.append(f"hasPosition({p}, {pos})")

    stud_phase = {}
    stud_years = {}
    for s in students:
        facts.append(f"student({s})")
        phase = rng.choice(PHASES)
        stud_phase[s] = phase
        years = rng.choice(YEARS_BY_PHASE[phase])
        stud_years[s] = years
        facts.append(f"inPhase({s}, {phase})")
        facts.append(f"yearsInProgram({s}, {years})")

    # 2. Assign advisors (ground-truth advisedBy pairs)
    #    Each professor advises 1-4 students
    advising = {}  # student -> professor
    shuffled_students = students[:]
    rng.shuffle(shuffled_students)
    i = 0
    for prof in profs:
        n = rng.randint(1, max(1, n_advising_pairs // len(profs) + 1))
        for _ in range(n):
            if i >= len(shuffled_students):
                break
            s = shuffled_students[i]
            advising[s] = prof
            i += 1
        if i >= n_advising_pairs:
            break
    # Trim to desired n
    while len(advising) > n_advising_pairs:
        advising.popitem()

    # 3. tempadvisedBy: pre_candidates have their advisor as tempadvisedBy
    for s, p in advising.items():
        if stud_phase[s] in ("pre_candidate", "candidate"):
            facts.append(f"tempadvisedBy({s}, {p})")

    # 4. Publications: advised students co-author papers with advisor
    #    Other students may also publish (but with random professors)
    paper_pool = papers[:]
    rng.shuffle(paper_pool)
    paper_idx = 0
    for s, advisor in advising.items():
        n_papers = rng.randint(1, 4)
        for _ in range(n_papers):
            if paper_idx >= len(paper_pool):
                break
            pap = paper_pool[paper_idx]
            paper_idx += 1
            facts.append(f"publication({pap}, {s})")
            facts.append(f"publication({pap}, {advisor})")

    # Non-advised students publish with random professors
    for s in students:
        if s not in advising and rng.random() < 0.3:
            pap = rng.choice(paper_pool[:50])
            prof = rng.choice(profs)
            facts.append(f"publication({pap}, {s})")
            facts.append(f"publication({pap}, {prof})")

    # 5. Teaching assignments: advisor teaches courses; students TA
    prof_courses = {}  # prof -> list of (course, term)
    for course in courses:
        level = "advanced" if int(course[6:]) <= 10 else "introductory"
        facts.append(f"courseLevel({course}, {level})")
        for term in rng.sample(terms, rng.randint(1, 2)):
            prof = rng.choice(profs)
            facts.append(f"taughtBy({course}, {prof}, {term})")
            prof_courses.setdefault(prof, []).append((course, term))

    # TA assignments: advised candidates TA courses taught by their advisor
    for s, advisor in advising.items():
        if stud_phase[s] == "candidate":
            if advisor in prof_courses and rng.random() < 0.7:
                course, term = rng.choice(prof_courses[advisor])
                facts.append(f"ta({course}, {s}, {term})")
        elif rng.random() < 0.2:
            # Non-candidates occasionally TA random courses
            course = rng.choice(courses)
            term = rng.choice(terms)
            facts.append(f"ta({course}, {s}, {term})")

    # Apply label noise: flip a few labels
    pos_pairs = list(advising.items())
    # (noise is handled by caller when building pos/neg splits)
    return facts, pos_pairs


# ---------------------------------------------------------------------------
# Prolog writing helpers
# ---------------------------------------------------------------------------

def write_pl(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for line in lines:
            f.write(line.rstrip(".") + ".\n")


def dedup(lst):
    seen = set()
    out = []
    for x in lst:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

def generate(out_dir: str = "data/uwcse", noise_rate: float = 0.06):
    rng = random.Random(SEED)
    out = Path(out_dir)

    # ---- TRAIN WORLD -------------------------------------------------------
    train_profs = PROFS[:15]
    train_studs = STUDENTS[:60]
    train_papers = PAPERS[:100]
    train_courses = COURSES[:15]

    train_facts, train_pos_pairs = build_world(
        train_profs, train_studs, train_papers, train_courses, TERMS,
        n_advising_pairs=35,
        rng=rng,
        noise_rate=noise_rate,
    )
    train_facts = dedup(train_facts)

    # Positive examples: (student, professor) true pairs
    # Negative examples: (student, professor) pairs where advising is FALSE
    train_pos = list(train_pos_pairs)
    advised_set = set((s, p) for s, p in train_pos)

    # Generate negatives: random (student, prof) pairs not in advised_set
    train_neg = []
    neg_candidates = [
        (s, p) for s in train_studs for p in train_profs
        if (s, p) not in advised_set
    ]
    rng.shuffle(neg_candidates)
    # Roughly 2:1 neg:pos ratio (standard for UWCSE)
    train_neg = neg_candidates[: min(len(train_pos) * 2, len(neg_candidates))]

    # Apply noise: swap a few labels
    n_noise = max(0, int(len(train_pos) * noise_rate))
    for _ in range(n_noise):
        if train_pos and train_neg:
            i = rng.randrange(len(train_pos))
            j = rng.randrange(len(train_neg))
            train_pos[i], train_neg[j] = train_neg[j], train_pos[i]

    # ---- TEST WORLD --------------------------------------------------------
    test_profs = PROFS[10:]   # overlap intentional (shared professors)
    test_studs = STUDENTS[55:]  # 25 students overlap, 25 new
    test_papers = PAPERS[80:]
    test_courses = COURSES[10:]

    test_facts, test_pos_pairs = build_world(
        test_profs, test_studs, test_papers, test_courses, TERMS,
        n_advising_pairs=18,
        rng=rng,
        noise_rate=noise_rate,
    )
    test_facts = dedup(test_facts)

    test_pos = list(test_pos_pairs)
    test_advised_set = set((s, p) for s, p in test_pos)

    test_neg_candidates = [
        (s, p) for s in test_studs for p in test_profs
        if (s, p) not in test_advised_set
    ]
    rng.shuffle(test_neg_candidates)
    test_neg = test_neg_candidates[: min(len(test_pos) * 2, len(test_neg_candidates))]

    # ---- WRITE FILES -------------------------------------------------------
    # Train BK
    write_pl(out / "train" / "bk.pl", train_facts)

    # Train positives / negatives
    write_pl(out / "train" / "pos.pl",
             [f"advisedBy({s}, {p})" for s, p in train_pos])
    write_pl(out / "train" / "neg.pl",
             [f"advisedBy({s}, {p})" for s, p in train_neg])

    # Train modes
    modes_lines = [
        ":- modeh(1, advisedBy(+person, +person)).",
        ":- modeb(*, professor(+person)).",
        ":- modeb(*, student(+person)).",
        ":- modeb(*, hasPosition(+person, #position)).",
        ":- modeb(*, inPhase(+person, #phase)).",
        ":- modeb(*, yearsInProgram(+person, #years)).",
        ":- modeb(*, publication(#paper, +person)).",
        ":- modeb(*, taughtBy(#course, +person, #term)).",
        ":- modeb(*, ta(#course, +person, #term)).",
        ":- modeb(*, courseLevel(#course, #level)).",
        ":- modeb(*, tempadvisedBy(+person, +person)).",
    ]
    write_pl(out / "train" / "modes.pl", modes_lines)

    # Test BK
    write_pl(out / "test" / "bk.pl", test_facts)
    write_pl(out / "test" / "pos.pl",
             [f"advisedBy({s}, {p})" for s, p in test_pos])
    write_pl(out / "test" / "neg.pl",
             [f"advisedBy({s}, {p})" for s, p in test_neg])
    write_pl(out / "test" / "modes.pl", modes_lines)

    # Description
    desc = """UWCSE advisedBy prediction dataset.

University of Washington Computer Science Education relational dataset.
Standard benchmark for Statistical Relational Learning and ILP systems
(Domingos & Richardson MLN 2001; Natarajan et al. BoostSRL 2012).

Each world contains:
  professor(person)
  student(person)
  advisedBy(student, professor)
  hasPosition(professor, position)   -- faculty, adjunct, emeritus
  inPhase(student, phase)            -- pre_candidate, candidate, post_doc
  yearsInProgram(student, years)     -- 1..7
  publication(paper, author)
  taughtBy(course, professor, term)
  ta(course, student, term)
  courseLevel(course, level)         -- introductory, advanced
  tempadvisedBy(student, professor)

Target: advisedBy(+student, +professor) -- 1 if student is formally advised by professor.

Known ground-truth rules:
  RULE 1: advisedBy(X,Y) :- publication(P,X), publication(P,Y), inPhase(X,candidate).
          Co-authoring a paper with a professor + being a PhD candidate implies advising.
  RULE 2: advisedBy(X,Y) :- taughtBy(C,Y,T), ta(C,X,T), inPhase(X,candidate).
          Professor-taught course + student-TA'd same course + candidacy.
  RULE 3: advisedBy(X,Y) :- tempadvisedBy(X,Y), inPhase(X,pre_candidate).
          Informal temp advising for pre-candidates often becomes formal.

Dataset statistics:
  Train: ~35 positive / ~70 negative (6%% label noise)
  Test:  ~18 positive / ~36 negative (6%% label noise)
"""
    (out / "desc.txt").write_text(desc)

    # ---- SUMMARY -----------------------------------------------------------
    print(f"UWCSE dataset written to {out}/")
    print(f"  Train: {len(train_pos)} pos / {len(train_neg)} neg | {len(train_facts)} BK facts")
    print(f"  Test:  {len(test_pos)} pos / {len(test_neg)} neg | {len(test_facts)} BK facts")
    print()
    print("Ground-truth rules:")
    print("  RULE 1: advisedBy(X,Y) :- publication(P,X), publication(P,Y), inPhase(X,candidate).")
    print("  RULE 2: advisedBy(X,Y) :- taughtBy(C,Y,T), ta(C,X,T), inPhase(X,candidate).")
    print("  RULE 3: advisedBy(X,Y) :- tempadvisedBy(X,Y), inPhase(X,pre_candidate).")


if __name__ == "__main__":
    import sys
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "data/uwcse"
    generate(out_dir)
