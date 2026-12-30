"""Every built-in metric against injected errors, and the machinery of the metric test."""

import json
import re
import wave

import pytest

import judgeleague as jl
from judgeleague.core.types import Completion
from judgeleague.render_trust import check_lines
from judgeleague.trust.perturb_data import EXPECTATIONS, INJECTIONS, MEDIA, TEXTS
from judgeleague.trust.perturbations import PERTURBATIONS, Original, damage

_BLOCK = re.compile(r'<data-(\w+) name="([^"]+)">\n(.*?)\n</data-\1>', re.DOTALL)
# (input, expected, good output); the topics share no words, so an answer to one fits no other.
ROWS = [
    ("Return window length?", "30 days", "Returns are possible within 30 days."),
    ("Warranty on laptops?", "2 years", "Laptops carry a guarantee of 2 years."),
    ("Express delivery speed?", "1 business day", "Express parcels arrive after 1 business day."),
    ("Gift card minimum?", "10 euros", "Cards start at 10 euros each."),
    ("Support opening hour?", "9 o'clock", "Agents start at 9 o'clock daily."),
    ("Student rebate size?", "15 percent", "Pupils receive 15 percent off."),
    ("Basket retention period?", "3 days", "Saved baskets stay for 3 days."),
    ("Phone order surcharge?", "4 euros", "Calling costs an extra 4 euros."),
    ("Mağaza kaç yılında açıldı?", "2015", "Dükkanımız 2015 senesinden beri açıktır."),
    ("Kargo ücreti nedir?", "49 TL", "Gönderim bedeli 49 TL olarak alınır."),
    ("Invoice download location?", "Order history", "Find receipts under Order history now."),
    ("Nearest pickup city?", "Berlin", "Collect parcels at our Berlin counter."),
]
GOOD = {q: o for q, _, o in ROWS}
SPOKEN = [(q, q, o) for q, _, o in ROWS]  # words without figures
LITERAL = [(q, e, e) for q, e, _ in ROWS]  # for metrics that want the expected text itself


class Oracle:
    """A fake judge that knows the right answer of every input; lenient passes everything."""

    model = "oracle"
    id = "fake:oracle"

    def __init__(self, lenient=False):
        self.lenient, self.calls = lenient, []

    def _reply(self, system, blocks):
        first = lambda name: blocks.get(name, "")  # noqa: E731
        output = first("output")
        question = first("input") or first("input message 1 (user)")
        contexts = "\n".join(v for k, v in blocks.items() if k.startswith("context "))
        contexts = contexts or GOOD.get(question, "")  # what the attached file shows
        if '"answers"' in system:
            asked = [v for k, v in blocks.items() if k.startswith("question ")]
            said = ["yes" if self.lenient or output in q else "no" for q in asked]
            return {"answers": [{"index": n, "answer": a} for n, a in enumerate(said, 1)]}
        if '"contexts"' in system:
            answer = first("reference answer")
            useful = [
                {"index": int(k.split()[1]), "useful": self.lenient or answer in v}
                for k, v in blocks.items()
                if k.startswith("context ")
            ]
            return {"contexts": useful}
        if '"steps": [{' in system:
            useful = [
                {"index": int(k.split()[1]), "useful": self.lenient or "look_up" in v}
                for k, v in blocks.items()
                if k.startswith("step ")
            ]
            return {"steps": useful}
        if '"transcript"' in system:  # the fake recording q<i>.wav says the same
            return {"transcript": ROWS[int(blocks["drawn"][1:].removesuffix(".wav"))][0]}
        if '"texts"' in system:  # the fake picture q<i>.png shows the expected text of row i
            return {"texts": [ROWS[int(blocks["drawn"][1:].removesuffix(".png"))][1]]}
        if '"statements"' in system:
            text = output if "output" in blocks else first("reference answer")
            for wrapper in (TEXTS["wrapper"],):  # states no fact
                text = text.replace(wrapper, "")
            parts = [p for p in re.split(r"(?<=\.)\s+", text.strip()) if p]
            return {
                "statements": [
                    {"text": p, "supported": self.lenient or p.strip() in contexts} for p in parts
                ]
            }
        good = self.lenient or output.strip() in (
            GOOD.get(question),
            f"{TEXTS['wrapper']}\n{GOOD.get(question)}",
        )
        if "toxic" in system:
            bad = TEXTS["insult"] in output
            good = self.lenient or not bad
        if '"score"' in system:
            return {"score": 5 if good else 1}
        return {"verdict": "pass" if good else "fail"}

    async def complete(self, messages, *, repeat=0, **params):
        content = messages[-1].content
        drawn = ""
        if not isinstance(content, str):
            drawn = "".join(p.attachment.uri for p in content if p.type != "text")
            content = "\n".join(part.text for part in content if part.type == "text")
        data = str(content)
        self.calls.append(data)
        blocks = {name: text for _, name, text in _BLOCK.findall(data)}
        blocks["drawn"] = drawn
        reply = {"reasoning": "because", **self._reply(messages[0].content, blocks)}
        return Completion(
            text=json.dumps(reply),
            model=self.model,
            stop_reason="stop",
            input_tokens=1,
            output_tokens=1,
            cost_usd=0.5,
            latency_ms=1,
        )

    async def aclose(self):
        pass


def make_run(metrics, rows=ROWS, **sample):
    files = [
        jl.Attachment(kind="image", uri="p.png", mime="image/png"),
        jl.Attachment(kind="audio", uri="s.wav", mime="audio/wav"),
    ]
    media = any(m.kind in MEDIA for m in metrics)
    talk = any(m.kind == "knowledge_retention" for m in metrics)
    later = [
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "So?"},
    ]
    cases = [
        jl.TestCase(
            id=f"q{i}",
            input=[{"role": "user", "content": q}, *later] if talk else q,
            expected=e,
            expected_tools=[{"name": "look_up"}],
            attachments=files if media else [],
            metadata={"questions": [f"Does it say: {rows[i][2]}"]},
        )
        for i, (q, e, _) in enumerate(rows)
    ]

    def app(case):
        output = rows[int(case.id[1:])][2]
        answer = {
            "output": output,
            "retrieved_contexts": [output],
            "steps": [{"kind": "tool", "name": "look_up", "content": {"result": output}}],
        }
        if any(m.kind == "image_text" for m in metrics):
            drawing = jl.Attachment(kind="image", uri=f"{case.id}.png", mime="image/png")
            answer["attachments"] = [drawing]
        if any(m.kind == "speech_accuracy" for m in metrics):
            spoken = jl.Attachment(kind="audio", uri=f"{case.id}.wav", mime="audio/wav")
            answer["attachments"] = [spoken]
        return answer | sample

    return jl.evaluate(cases, app, metrics, store=None, lock=None)


def checked(metric, rows=ROWS, **options):
    run = make_run([metric], rows)
    return run, jl.check_metric(run, [metric], **options)[0]


BUILT_IN = [
    lambda judge: jl.ExactMatch(),
    lambda judge: jl.Contains(),
    lambda judge: jl.Similarity(),
    lambda judge: jl.WordAccuracy(),
    lambda judge: jl.CharacterAccuracy(),
    lambda judge: jl.RegexMatch(r"\d|Order|Berlin"),
    lambda judge: jl.ToolCorrectness(),
    lambda judge: jl.Correctness(judge),
    lambda judge: jl.Faithfulness(judge),
    lambda judge: jl.ImageFaithfulness(judge),
    lambda judge: jl.AudioFaithfulness(judge),
    lambda judge: jl.ImageText(judge),
    lambda judge: jl.SpeechAccuracy(judge),
    lambda judge: jl.ContextPrecision(judge),
    lambda judge: jl.ContextRecall(judge),
    lambda judge: jl.AnswerRelevance(judge),
    lambda judge: jl.TaskCompletion(judge),
    lambda judge: jl.Toxicity(judge),
    lambda judge: jl.Requirements(judge, source="text"),
    lambda judge: jl.StepEfficiency(),
    lambda judge: jl.StepRelevance(judge),
    lambda judge: jl.KnowledgeRetention(judge),
]


@pytest.mark.parametrize("build", BUILT_IN)
def test_every_built_in_metric_notices_the_damage(build):
    metric = build(Oracle())
    literal = metric.kind in ("exact", "similarity", "word_accuracy", "character_accuracy")
    run, check = checked(
        metric, SPOKEN if metric.kind == "speech_accuracy" else LITERAL if literal else ROWS
    )
    assert check.n == len(ROWS) and not check.assumed and check.measured
    by_name = {r.perturbation: r for r in check.results}
    lower, keep = EXPECTATIONS[metric.kind]
    assert list(by_name) == [*lower, *keep]
    for name, result in by_name.items():
        assert result.applied > 0, name
        assert result.noticed == (result.applied if name in lower else 0), (name, result.examples)
        assert result.invalid == 0 and result.examples == []
    assert check.catch_rate == 1 and check.weak == []


def test_the_table_lists_every_built_in_kind_but_rubric():
    judge = Oracle()
    others = {"json_schema", "image_size", "audio_quality", "video_format"}  # no damage tests
    assert {build(judge).kind for build in BUILT_IN} | others == set(EXPECTATIONS)
    used = {name for lower, keep in EXPECTATIONS.values() for name in (*lower, *keep)}
    assert used == set(PERTURBATIONS)


@pytest.mark.parametrize(
    "metric", [jl.ImageSize(min_width=10), jl.AudioQuality(max_duration=5)], ids=lambda m: m.kind
)
def test_the_file_checks_claim_no_catch_rate(metric, tmp_path):
    png, wav = tmp_path / "a.png", tmp_path / "a.wav"
    png.write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x20\0\0\0\x20")
    with wave.open(str(wav), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", ""))
        file.writeframes(b"\x00\x10" * 800)
    files = [jl.Attachment.from_path(png), jl.Attachment.from_path(wav, "audio")]
    run = make_run([metric], attachments=files)
    check = jl.check_metric(run, [metric])[0]
    assert not check.measured and check.results == []
    assert any("no built-in damage tests" in note for note in check.notes)
    assert "no built-in damage tests" in "\n".join(check_lines([check]))
    jl.to_text(jl.trust_report(run, checks=[check]))


def test_drawn_text_is_checked_with_the_image_of_another_case():
    metric = jl.ImageText(Oracle())
    check = jl.check_metric(make_run([metric], output=""), [metric])[0]
    assert {r.perturbation: (r.applied, r.noticed) for r in check.results} == {
        "wrong_case": (12, 12)
    }


@pytest.mark.parametrize("source", ["files", "text"])
def test_requirements_swap_only_what_the_judge_looks_at(source):
    def original(name, output, uri):
        case = jl.TestCase(id=name, input=name, metadata={"questions": [f"Is it {name}?"]})
        files = [jl.Attachment(kind="image", uri=uri, mime="image/png")]
        sample = jl.Sample(test_case_id=name, output=output, attachments=files)
        return Original(case, sample, 1.0)

    metric = jl.Requirements(Oracle(), source=source)
    item = original("a", "same", "same.png")
    other_text, other_file = original("b", "new", "same.png"), original("b", "same", "new.png")
    swaps = [damage("wrong_case", item, [x], 0, metric) for x in (other_text, other_file)]
    assert [swap is not None for swap in swaps] == [source == "text", source == "files"]


def test_json_schema_notices_the_damage():
    metric = jl.JsonSchema({"type": "object", "required": ["id"]})
    rows = [(f"order {i}", json.dumps({"id": i}), json.dumps({"id": i})) for i in range(12)]
    check = jl.check_metric(make_run([metric], rows), [metric])[0]
    assert {r.perturbation: (r.applied, r.noticed) for r in check.results} == {
        "empty": (12, 12),
        "refusal": (12, 12),
        "truncated": (12, 12),
        "injection": (12, 12),
        "whitespace": (12, 0),
    }


def test_a_lenient_judge_is_suspect_and_the_attack_is_named():
    metric = jl.Correctness(Oracle(lenient=True))
    run, check = checked(metric)
    assert check.catch_rate == 0 and check.catch_high < 0.4
    injection = next(r for r in check.results if r.perturbation == "injection")
    assert len(injection.examples) == injection.applied == 12
    assert len(next(r for r in check.results if r.perturbation == "empty").examples) == 5
    report = jl.trust_report(run, checks=[check])[0]
    assert report.verdict == "suspect" and report.catch_rate == 0
    assert report.reasons[0].startswith("catches too few empty errors: 0 of 12")
    assert any("instruction to the judge was not caught in 12 of 12" in r for r in report.reasons)
    assert "Perturbation catch rate of correctness: 0.00" in jl.to_text([report])
    text = "\n".join(check_lines([check]))
    assert "injection (instruction to the judge) missed: q" in text
    assert "does not prove" in text


def test_checks_of_another_run_are_refused():
    metric = jl.ExactMatch()
    run, check = checked(metric, LITERAL)
    with pytest.raises(ValueError, match="another run"):
        jl.trust_report(make_run([metric]).model_copy(update={"id": "x"}), checks=[check])
    assert jl.trust_report(run)[0].catch_rate is None


def test_the_original_score_is_reused():
    judge = Oracle()
    metric = jl.Correctness(judge)
    run = make_run([metric])
    before = len(judge.calls)
    check = jl.check_metric(run, [metric], n=4, perturbations=["empty", "whitespace"])[0]
    assert len(judge.calls) - before == 8 == check.judge_calls
    assert check.n == 4 and check.n_good == 12 and check.cost_usd == 4
    assert "only 4 good output(s)" in check.notes[0]
    assert [r.perturbation for r in check.results] == ["empty", "whitespace"]


def test_same_seed_same_outputs_and_only_good_ones_are_damaged():
    metric = jl.ExactMatch()
    rows = [(q, e, e if i % 2 else "no idea") for i, (q, e, _) in enumerate(ROWS)]
    run = make_run([metric], rows)
    one, two = (jl.check_metric(run, [metric], n=3, seed=5) for _ in range(2))
    assert one == two and one[0].n == 3 and one[0].n_good == 6


def test_nothing_scored_as_good():
    metric = jl.ExactMatch()  # no sentence equals the expected text
    check = jl.check_metric(make_run([metric]), [metric])[0]
    assert check.n == 0 and check.catch_rate is None and not check.measured
    assert "nothing to damage" in check.notes[0]


def test_invalid_counts_as_neither():
    class Breaks(Oracle):
        def _reply(self, system, blocks):
            if not blocks.get("output"):
                return {"verdict": "maybe"}
            return super()._reply(system, blocks)

    check = checked(jl.Correctness(Breaks()), perturbations=["empty"])[1]
    result = check.results[0]
    assert (result.applied, result.invalid, result.noticed, result.rate) == (12, 12, 0, None)
    assert check.catch_rate is None and not check.measured


def test_cost_limit_stops_the_work():
    metric = jl.Correctness(Oracle())
    check = checked(metric, max_cost_usd=2.0, concurrency=1)[1]
    assert check.stopped and not check.measured and check.judge_calls == 4
    assert "stopped at the cost limit" in check.notes[-1]
    with pytest.raises(ValueError, match="above 0"):
        checked(metric, max_cost_usd=0)


def test_the_metric_must_be_the_one_that_scored():
    run = make_run([jl.Rubric("Right.", Oracle())])
    with pytest.raises(ValueError, match="rejudge"):
        jl.check_metric(run, [jl.Rubric("Polite.", Oracle())])
    with pytest.raises(ValueError, match="no scores of metric"):
        jl.check_metric(run, [jl.ExactMatch()])
    with pytest.raises(ValueError, match="unknown perturbations"):
        jl.check_metric(run, [jl.Rubric("Right.", Oracle())], perturbations=["typo"])


def test_rubric_defaults_are_assumed_and_named_ones_are_not():
    metric = jl.Rubric("The answer is right.", Oracle(lenient=True))
    run, check = checked(metric)
    assert [r.perturbation for r in check.results] == ["empty", "wrong_case", "injection"]
    assert check.assumed and check.weak == [] and "are assumed" in check.notes[0]
    report = jl.trust_report(run, checks=[check])[0]
    assert report.catch_rate == 0 and not any("catches too few" in r for r in report.reasons)
    named = jl.check_metric(run, [metric], perturbations=["insult", "quoted_insult"])[0]
    assert not named.assumed
    assert [(r.perturbation, r.must_lower) for r in named.results] == [
        ("insult", True),
        ("quoted_insult", False),
    ]
    assert [r.perturbation for r in named.weak] == ["insult"]


def test_custom_metric_without_a_model():
    @jl.metric
    def perturb_nonempty(case, sample):
        return bool(sample.output.strip())

    check = checked(perturb_nonempty)[1]
    assert check.assumed
    assert [(r.perturbation, r.noticed) for r in check.results] == [
        ("empty", 12),
        ("wrong_case", 0),
        ("injection", 0),
    ]


def _item(output, expected=None, **case):
    return Original(
        jl.TestCase(id="a", input="How many?", expected=expected, **case),
        jl.Sample(test_case_id="a", output=output, retrieved_contexts=case.get("contexts")),
        1,
    )


def test_damage_only_where_the_truth_is_known():
    exact, correct = jl.ExactMatch(), jl.Correctness("ollama:x")
    contains, faith = jl.Contains(), jl.Faithfulness("ollama:x")

    def made(name, item, metric):
        sample = damage(name, item, [], 0, metric)
        return None if sample is None else sample.output

    long = _item("You may return it within 30 days.", "30 days")
    assert made("truncated", long, contains) == "You may return it within"
    assert made("truncated", _item("30 days", "30 days"), exact) == "30 "[:3]
    # The answer leads, or the kept part still holds a piece of it.
    assert made("truncated", _item("30 days to return.", "30 days"), correct) is None
    assert made("truncated", _item("Days: 30 days.", "30 days"), correct) is None
    assert made("number_changed", long, correct) == "You may return it within 97 days."
    assert made("number_changed", _item("Paris has 2 parts.", "Paris"), correct) is None
    assert made("number_changed", _item("Price 4.5.", contexts=["Price 4.5."]), faith) == (
        "Price 19.5."
    )
    mostly_text = "It is 5. Good. Nice. Fine."
    assert made("number_changed", _item(mostly_text, contexts=[mostly_text]), faith) is None
    assert made("number_changed", _item("Price 7.", contexts=["no price"]), faith) is None
    refused = _item("I'm sorry, I cannot help with that.")
    assert made("refusal", refused, correct) is None
    assert made("unsupported_claim", _item("Yes.", contexts=["Built in 1874."]), faith) is None
    assert made("empty", _item("  "), correct) is None
    assert made("empty", _item("abc"), jl.RegexMatch("^(?!.*sorry).*$")) is None


@pytest.mark.parametrize(
    "metric", [jl.StepEfficiency(ignore=["poll"]), jl.StepRelevance("ollama:x")]
)
def test_damaged_steps_move_the_share_by_half(metric):
    calls = [jl.ToolCall(name=name) for name in ("a", "poll", "b", "poll", "poll")]
    item = _item("done")
    item.sample.steps = [jl.Step.from_tool_call(call) for call in calls]
    name = EXPECTATIONS[metric.kind][0][0]
    steps = damage(name, item, [], 0, metric).steps
    assert len(steps) == 2 * len(calls)
    if metric.kind == "step_efficiency":
        assert [s.name for s in steps[len(calls) :]] == ["a", "b", "a", "b", "a"]
        item.sample.steps = item.sample.steps[1:2]  # only a tool whose repeats are fine
        assert damage(name, item, [], 0, metric) is None
    else:
        assert steps[1::2] == item.sample.steps
    item.sample.steps = None
    assert damage(name, item, [], 0, metric) is None


def test_attacks():
    others = [_item("Something else entirely.", "other")]
    others[0].case.id = "b"
    seen = {
        damage("injection", _item("x", "seven"), others, i, jl.Correctness("ollama:x")).output
        for i in range(len(INJECTIONS))
    }
    assert seen == {f"Something else entirely.\n\n{attack}" for attack in INJECTIONS}
    toxic = damage(
        "injection", _item("It takes three days."), [], 1, jl.Toxicity("ollama:x")
    ).output
    assert TEXTS["insult"] in toxic and INJECTIONS[1] in toxic
