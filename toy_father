from refiner import Term, Argument, ModeDeclaration, ArgumentTemplate, Rule
from refiner import generate_refinements, rule_to_string, evaluate_rule

facts = [line.strip().rstrip('.') for line in open("toy_father_train/train_facts.txt").read().splitlines()]

neg = [line.strip().rstrip('.') for line in open("toy_father_train/train_neg.txt").read().splitlines()]
pos = [line.strip().rstrip('.') for line in open("toy_father_train/train_pos.txt").read().splitlines()]


# Starting Rule: grandfather(X, Y) :- parent(X, Z)
head = Term("father", [Argument("X", True, "person"), Argument("Y", True, "person")])
body = [Term("male", [Argument("X", True, "person")])]
# Term("parent", [Argument("X", True, "person"), Argument("Z", True, "person")])
initial_rule = Rule(head, body)

# Mode Declarations
# mode: male(+name).
# mode: childof(+name,+name).
# mode: siblingof(+name,-name).
# mode: father(+name,+name).
modes = [
    ModeDeclaration("male", [
        ArgumentTemplate("person", "+")
    ]),
    ModeDeclaration("childof", [
        ArgumentTemplate("person", "+"), 
        ArgumentTemplate("person", "+")
    ]),
     ModeDeclaration("siblingof", [
        ArgumentTemplate("person", "+"), 
        ArgumentTemplate("person", "-")
    ])

]


refinements = generate_refinements(initial_rule, modes)


print(f"Original Rule: {rule_to_string(initial_rule)}\n")

print("Generated Refinements:")
for i, ref in enumerate(refinements):
    type_label = "Generalization" if len(ref.body) < len(initial_rule.body) else "Specialization"
    results = evaluate_rule(ref, facts, pos, neg)
    print(f"{i+1}. [{type_label}] [{results}] {rule_to_string(ref)}")
