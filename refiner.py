from pyswip import Prolog
from collections import namedtuple
from itertools import product

Argument = namedtuple("Argument", ["value", # X, Y, "sam"
                                   "is_variable", # True/False 
                                   "type"]) # type of variable/value, e.g., person

Term = namedtuple("Term", ["predicate_name", # str
                           "arguments"]) # Argument

ArgumentTemplate = namedtuple("ArgumentTemplate", ["type", # type of variable/value, e.g., person
                                                   "mode"]) # '+'/'-'/'#'. + indicates existing variable, - indicates new variable, and # indicates constant value
ModeDeclaration = namedtuple("Mode", ["predicate_name", "argument_templates"])


Rule= namedtuple("Rule", ["head", # e.g., Term("grandfather", [Argument("X", True, "person"), Argument("Y", True, "person")])" 
                          "body"]) # e.g., [Term("parent", [Argument("X", True, "person"), Argument("Z", True, "person")]), Term("parent", [Argument("Z", True, "person"), Argument("Y", True, "person")])]

def generate_refinements(rule, modes):
    generalizations = generate_generalizations(rule, modes)
    specializations = generate_specializations(rule, modes)
    return generalizations + specializations

def generate_generalizations(rule, modes):
    """
    Removes one literal from the body of the rule.
    """
    generalizations = []
    
    # Generalization by removal is only possible if there is at least one literal in the body.
    for i in range(len(rule.body)):
        # Create a new body excluding the literal at index i
        new_body = rule.body[:i] + rule.body[i+1:]
        new_rule = Rule(rule.head, new_body)
        generalizations.append(new_rule)
    return generalizations

from collections import defaultdict

def generate_specializations(rule, modes):
    """
    Adds one literal to the body based on mode declarations.
    """
    specializations = []
    
    # Collect all existing variables and their types from the current rule
    # for '+' (input) mode requirements.
    var_counter = 0
    existing_vars = defaultdict(set) # type -> set of variable_names
    all_terms = [rule.head] + rule.body
    for arg in (arg for term in all_terms for arg in term.arguments if arg.is_variable):        
        existing_vars[arg.type].add(arg.value)
        var_counter += 1
    
    # Iterate through modes to create new terms
    for mode in modes:
        predicate_name = mode.predicate_name
        possible_values = []
        for template in mode.argument_templates:
            if template.mode == '+':
                # reuse existing args
                possible_values.append([Argument(var_name, True, template.type) for var_name in existing_vars[template.type]])
                
            elif template.mode == '-':
                possible_values.append([Argument(f"V{var_counter}", True, template.type)])
                var_counter += 1
            else: # constant case ignored
                possible_values.append([Argument("const", False, template.type)])
        
        for args in product(*possible_values):
            new_literal = Term(mode.predicate_name, args)
            new_rule = Rule(rule.head, rule.body + [new_literal])
            specializations.append(new_rule)
    return specializations



def rule_to_string(rule):
    """Converts a Rule object into a standard Prolog string 'head :- body.'"""
    head_str = term_to_string(rule.head)
    
    if not rule.body:
        return f"{head_str}."
        
    body_parts = [term_to_string(t) for t in rule.body]
    return f"{head_str} :- {', '.join(body_parts)}."

def term_to_string(term):
    """Converts a Term object into 'predicate(Arg1, Arg2, ...)'"""
    args_str = ", ".join([str(arg.value) for arg in term.arguments])
    return f"{term.predicate_name}({args_str})"


def evaluate_rule(rule, background_facts, pos_examples, neg_examples):
    prolog = Prolog()
    
    for fact in background_facts:
        prolog.assertz(fact.rstrip('.')) 
    
    prolog_rule = rule_to_string(rule)
    
    prolog.assertz(prolog_rule.rstrip('.'))

    tp = sum(1 for pos in pos_examples if list(prolog.query(pos.rstrip('.'))))
    tn = sum(1 for neg in neg_examples if not list(prolog.query(neg.rstrip('.'))))

    prolog.retract(prolog_rule.rstrip('.'))

    total = len(pos_examples) + len(neg_examples)
    return (tp + tn) / total if total > 0 else 0
