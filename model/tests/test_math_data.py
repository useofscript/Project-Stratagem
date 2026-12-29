import ast
import hashlib
import json
import operator
import random
import re
from fractions import Fraction

import pytest

from stratagem_model import math_data
from stratagem_model.sft import encode_messages
from stratagem_model.tokenizer import ByteTokenizer

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def evaluate(expression: str) -> Fraction:
    """Exact value of a calculator expression (+ - * / and brackets)."""
    def walk(node):
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        raise ValueError(expression)
    return walk(ast.parse(expression, mode="eval").body)


SIGNS = {"+": operator.add, "-": operator.sub, "×": operator.mul, "x": operator.mul, "*": operator.mul,
         "÷": operator.truediv, "/": operator.truediv}
# "A sign B = C" where C ends the claim (a full stop, comma, the end or a word follows).
CLAIM = re.compile(r"(?<![\d./$-])(?<![-+×x*÷/(] )(\d+) ([+\-×x*÷/]) (\d+) = (-?\d+(?:\.\d+)?)(?: remainder (\d+))?(?=\.(?!\d)|,|$| (?!x )[a-z])")

GSM8K_ROWS = [
    {"question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                 "How many clips did Natalia sell altogether in April and May?",
     "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether "
               "in April and May.\n#### 72"},
    {"question": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
                 "How much did she earn?",
     "answer": "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = "
               "$<<0.2*50=10>>10.\n#### 10"},
]


def gsm8k_file(tmp_path):
    path = tmp_path / "gsm8k-train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in GSM8K_ROWS), encoding="utf-8")
    return path


def sample(count=4000, seed=3):
    stream = math_data.problems(seed)
    return [next(stream) for _ in range(count)]


def test_every_generator_runs_many_times():
    rng = random.Random(0)
    for maker, _ in math_data.GENERATORS:
        for _ in range(2000):
            problem = maker(rng)
            assert problem.question and problem.steps and problem.answer


def test_final_step_states_the_answer():
    for problem in sample():
        assert problem.answer in problem.steps[-1], (problem.question, problem.steps)


def test_every_worked_step_is_right():
    checked = 0
    for problem in sample():
        for step in problem.steps:
            for a, sign, b, c, left in CLAIM.findall(step):
                if left:
                    assert int(a) == int(b) * int(c) + int(left) and int(left) < int(b), step
                else:
                    value = SIGNS[sign](Fraction(int(a)), Fraction(int(b)))
                    assert value == Fraction(c), (step, problem.question)
                checked += 1
    assert checked > 3000


def test_calculator_sums_match_their_results():
    for problem in sample():
        if problem.expression:
            assert math_data.fmt(evaluate(problem.expression)) == problem.result, problem


def test_fmt_matches_the_calculator():
    assert math_data.fmt(84) == "84"
    assert math_data.fmt(Fraction(7, 2)) == "3.5"
    assert math_data.fmt(Fraction(1, 3)) == "0.333333"
    assert math_data.fmt(-63) == "-63"


@pytest.mark.parametrize("text", ["What is 12 times 7?", "7 × 12 = 84.", "12*7", "Multiply 12 by 7 and tell me the result.",
                                  "add 38 and 47", "half of 90", "3 squared", "Which is bigger, 0.65 or 0.7?",
                                  "What is 100 minus 37?"])
def test_held_out_sums_are_found(text):
    assert math_data.is_held_out([text])


@pytest.mark.parametrize("text", ["112 × 7 = 784.", "12 × 70 = 840.", "What is 12 times 8?", "13 squared", "0.75 or 0.6"])
def test_other_sums_are_not_held_out(text):
    assert not math_data.is_held_out([text])


def test_extra_questions_from_a_file_are_kept_out(tmp_path):
    card = tmp_path / "card.jsonl"
    card.write_text(json.dumps({"question": "What is 2 + 2?", "answer": "4"}) + "\n", encoding="utf-8")
    exclude = math_data.load_exclude([str(card)])
    assert math_data.is_held_out(["what is 2+2"], exclude)
    assert not math_data.is_held_out(["What is 2 + 3?"], exclude)


def test_nothing_generated_is_held_out():
    records, _ = math_data.chat_records(800, context=512, seed=5)
    for record in records:
        for message in record["messages"]:
            text = message.get("content") or json.dumps(message.get("tool_calls"))
            assert not math_data.is_held_out([text]), text


def test_chat_records_fit_and_use_the_calculator_correctly(tmp_path):
    gsm8k = math_data.read_gsm8k(gsm8k_file(tmp_path))
    records, counts = math_data.chat_records(300, context=512, seed=1, gsm8k=gsm8k, gsm8k_count=5)
    assert counts["maths_worked"] + counts["maths_calculator"] == 300
    assert counts["maths_gsm8k"] == 2
    assert 60 < counts["maths_calculator"] < 160
    for record in records:
        ids, _ = encode_messages(record["messages"], ByteTokenizer(), 512)
        assert len(ids) <= 513
        assert record["metadata"]["domain"] == "maths"
        messages = record["messages"]
        for index, message in enumerate(messages):
            for call in message.get("tool_calls") or []:
                assert call["name"] == "calculator"
                result = messages[index + 1]["content"]
                assert math_data.fmt(evaluate(call["arguments"]["expression"])) == result
                assert result in messages[index + 2]["content"]
    endings = sorted(r["messages"][-1]["content"].splitlines()[-1] for r in records if r["metadata"]["license"] == "MIT")
    assert endings == ["The answer is 10.", "The answer is 72."]


def test_times_in_words_becomes_a_star():
    rng = random.Random(2)
    seen = 0
    for _ in range(400):
        made = math_data.calculator_call(rng)
        if made is None:
            continue
        question = made[0][0]["content"]
        expression = made[0][1]["tool_calls"][0]["arguments"]["expression"]
        if re.search(r"\d times|multiplied|product", question):
            assert "*" in expression
            seen += 1
        if "minus" in question or "take away" in question.lower():
            assert "-" in expression
        if "divided" in question:
            assert "/" in expression
    assert seen > 20


def test_gsm8k_answers_are_cleaned(tmp_path):
    steps, final = math_data.clean_gsm8k_answer(GSM8K_ROWS[0]["answer"])
    assert final == "72" and "<<" not in steps
    assert steps.splitlines()[0] == "Natalia sold 48/2 = 24 clips in May."
    problems = math_data.read_gsm8k(gsm8k_file(tmp_path))
    assert [p.extra["line"] for p in problems] == [1, 2]


def test_fetch_gsm8k_checks_licence_and_contents(tmp_path):
    data = b"{}\n"
    good = "MIT License\n\nPermission is hereby granted, free of charge, to any person".encode()

    def getter(url, timeout=60.0):
        return good if url == math_data.GSM8K_LICENSE_URL else data

    with pytest.raises(math_data.MathDataError, match="changed"):
        math_data.fetch_gsm8k(tmp_path, getter)
    with pytest.raises(math_data.MathDataError, match="licence"):
        math_data.fetch_gsm8k(tmp_path, lambda url, timeout=60.0: b"All rights reserved")


def test_fetch_gsm8k_keeps_a_checked_copy(tmp_path, monkeypatch):
    data = b'{"question": "q", "answer": "1 + 1 = 2\\n#### 2"}\n'
    monkeypatch.setattr(math_data, "GSM8K_TRAIN_SHA256", hashlib.sha256(data).hexdigest())
    calls = []

    def getter(url, timeout=60.0):
        calls.append(url)
        return b"MIT License Permission is hereby granted, free of charge" if url == math_data.GSM8K_LICENSE_URL else data

    path, source = math_data.fetch_gsm8k(tmp_path, getter)
    assert path.read_bytes() == data and source["license"] == "MIT"
    math_data.fetch_gsm8k(tmp_path, getter)
    assert calls.count(math_data.GSM8K_TRAIN_URL) == 1


def test_book_text_has_worked_blocks_and_every_gsm8k_problem(tmp_path):
    output = tmp_path / "maths.txt"
    report = math_data.write_book(output, 0.2, gsm8k_path=gsm8k_file(tmp_path))
    text = output.read_text(encoding="utf-8")
    blocks = [b for b in text.split("\n\n") if b.strip()]
    assert report["bytes"] >= 200_000 and len(blocks) > 500
    assert all(re.search(r"^(Question|Problem|Example): ", b) and "\nAnswer: " in b for b in blocks)
    assert "Natalia sold 48/2 = 24 clips in May." in text and "Weng earns" in text
    assert [s["license"] for s in report["sources"]] == [math_data.LICENSE, "MIT"]
    again = tmp_path / "again.txt"
    assert math_data.write_book(again, 0.2, gsm8k_path=gsm8k_file(tmp_path))["sha256"] == report["sha256"]
