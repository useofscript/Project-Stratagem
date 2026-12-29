import gzip
import io
import json
import zipfile

from stratagem_model import chat_data, chat_session, gnb_knowledge
from stratagem_model.sft import SFTDataset
from stratagem_model.tokenizer import ByteTokenizer

TERMS = """
pages.terms = async () => {
  show(html`<div class="terms">
    <h1>Guts&amp;Bolts Terms of Service</h1>
    <p class="muted small">Last updated November 25, 2026. By making an account you agree to these terms.</p>
    <h2>3. Your account</h2>
    <ul>
      <li>One person, one account is the normal way to play. Don't make accounts to dodge a ban, to farm Bolts or to
        vote on your own games.</li>
    </ul>
    <h2>4. Bolts</h2>
    <ul>
      <li><b>No real-money trading.</b> Selling or buying Bolts, items or accounts for real money (or gift cards,
        crypto, or anything else outside Guts&amp;Bolts) isn't allowed.</li>
    </ul>
    <h2>5. Trading</h2>
    <ul><li>Trades are between players. Look closely before you accept one: trades are final.</li></ul>
    <h2>7. Rules</h2>
    <p>Mature content is allowed; being a menace isn't. Don't:</p>
    <ul>
      <li>threaten, stalk, dox (share someone's personal info) or seriously harass anyone;</li>
      <li>share your own or anyone else's personal info, like real names, addresses, phone numbers or emails;</li>
      <li>pretend to be staff or another player.</li>
    </ul>
    <h2>8. Chat</h2>
    <ul><li>Swearing is allowed. The text filter still hides slurs and personal info.</li></ul>
  </div>`);
};
"""

SCRIPT_HELP = r'''
const std::vector<Entry>& all() {
    static const std::vector<Entry> list = {
        {"Effects.Blood", "Effects.Blood(position, amount?, direction?)", "A spray of blood (when gore is on)", true},
        {"getmouse3d", "getmouse3d(distance?, ignore?) -> Vector3, BasePart?, Vector3",
         "The spot in the world under the mouse. "
         "e.g. local pos, part = getmouse3d()", true},
        {"FindFirstChild", "obj:FindFirstChild(name) -> Instance?", "The child with that name, or nil", false},
    };
    return list;
}
'''

FILES = {
    "README.md": "# Guts and Bolts\nA game engine and platform.\nIt comes as two apps that\nwork together.\n\n"
                 "## Building\nPress Build in Studio. Ask builder@example.com for help.\n- one\n- two\n",
    "assets/fyxa/skills/obby.md": "# Obby\nMake platforms to jump across, then a finish pad at the end of the course.\n",
    "assets/fyxa/evals/report-card.jsonl": '{"prompt": "SECRET EVAL QUESTION that must never be trained on"}\n',
    "docs/operations/production-database.md": "# Prod\nThe production database lives on a private server somewhere.\n",
    "docs/engine/leaky.md": "# Leaky\n" + "token = 'abcdefghijklmnopqrstuvwxyz123456'\n",
    "website/app/app.js": TERMS,
    "src/scripting/ScriptHelp.cpp": SCRIPT_HELP,
    "worker/roadmap/fyxa-moderation.js": "export default {\n  id: 'fyxa-moderation', title: 'AI safety check for staff', "
        "status: 'done', version: '0.8.0', pr: 292,\n  text: 'Staff decide what happens, never the AI.',\n};\n",
    "worker/roadmap/later.js": "export default { id: 'later', title: 'Flipbooks', status: 'planned', version: '', "
        "text: 'Animated pictures in games.' };\n",
    "worker/updates/foremans-picks.js": "export default {\n  id: 'foremans-picks', name: \"Foreman's Picks\", "
        "version: '0.8.3',\n  summary: 'Staff can change the rewards.',\n  items: [\n    'Staff get an Edit button',\n"
        "    'Limited items can\\'t be rewards',\n  ],\n};\n",
}


def write_repo(root):
    for path, text in FILES.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return root


def test_reads_only_the_wanted_files():
    assert gnb_knowledge.wanted("assets/fyxa/skills/obby.md")
    assert gnb_knowledge.wanted("worker/roadmap/x.js") and not gnb_knowledge.wanted("worker/roadmap/sub/x.js")
    assert not gnb_knowledge.wanted("assets/fyxa/evals/report-card.jsonl")
    assert not gnb_knowledge.wanted("docs/operations/production-database.md")
    assert not gnb_knowledge.wanted("src/server/Server.cpp")


def test_zip_and_folder_give_the_same_files(tmp_path):
    root = write_repo(tmp_path / "repo")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for path, text in FILES.items():
            bundle.writestr(f"guts-bolts-main/{path}", text)
    assert gnb_knowledge.files_from_zip(buffer.getvalue()) == gnb_knowledge.files_from_dir(root)


def test_parse_scrubs_emails_and_skips_secrets(tmp_path):
    knowledge = gnb_knowledge.parse(gnb_knowledge.files_from_dir(write_repo(tmp_path)))
    text = gnb_knowledge.corpus_text(knowledge)
    assert "builder@example.com" not in text and "[email removed]" in text
    assert "abcdefghijklmnop" not in text and "docs/engine/leaky.md" in knowledge.skipped
    assert "SECRET EVAL" not in text and "production database" not in text
    assert "A game engine and platform. It comes as two apps that work together." in text  # wrapping joined
    assert "- one\n- two" in text                                                          # lists kept
    assert [e.name for e in knowledge.help] == ["Effects.Blood", "getmouse3d", "FindFirstChild"]
    assert knowledge.help[1].about == "The spot in the world under the mouse. e.g. local pos, part = getmouse3d()"
    assert {e["title"] for e in knowledge.roadmap} == {"AI safety check for staff", "Flipbooks"}
    assert knowledge.updates[0]["name"] == "Foreman's Picks"
    assert knowledge.updates[0]["items"] == ["Staff get an Edit button", "Limited items can't be rewards"]
    terms = {s.title for s in knowledge.terms}
    assert "7. Rules" in terms and "Guts&Bolts Terms of Service" in terms


def test_rules_read_as_dont_lines():
    knowledge = gnb_knowledge.parse(FILES)
    lines = gnb_knowledge.rule_lines(knowledge)
    assert "Don't pretend to be staff or another player." in lines
    assert "Don't share your own or anyone else's personal info, like real names, addresses, phone numbers or emails." in lines
    assert "Mature content is allowed; being a menace isn't." in lines


def test_moderation_answers_quote_the_rule_and_leave_it_to_staff():
    knowledge = gnb_knowledge.parse(FILES)
    records, missing = gnb_knowledge.moderation_records(knowledge, 200, gnb_knowledge.random.Random(1))
    assert records
    lines = set(gnb_knowledge.rule_lines(knowledge))
    for record in records:
        answer = record["messages"][1]["content"]
        quoted = answer.split('"')[1] if answer.count('"') >= 2 else None
        assert quoted and any(line.startswith(quoted) for line in lines), answer
        if answer.startswith("Not okay"):
            assert "Flag it for staff" in answer and "not the AI" in answer
        else:
            assert answer.startswith("Okay")
        assert record["metadata"]["domain"] == gnb_knowledge.MODERATION_DOMAIN
    # Rules this small Terms page lacks are skipped, never guessed.
    assert "scam or password" in missing and "pretending to be staff" not in missing


def test_heldout_topics_never_reach_training():
    knowledge = gnb_knowledge.parse(FILES)
    train, heldout, info = gnb_knowledge.chat_records(knowledge, moderation=300)
    train_topics = {r["metadata"]["topic"] for r in train}
    heldout_topics = {r["metadata"]["topic"] for r in heldout}
    assert heldout and not train_topics & heldout_topics
    assert all(gnb_knowledge.is_heldout(t) for t in heldout_topics)
    again, _, _ = gnb_knowledge.chat_records(knowledge, moderation=300)
    assert again == train  # same seed, same data


def test_build_pack_and_chat_data(tmp_path):
    pack = tmp_path / "StratagemTraining" / "gnb"
    assert gnb_knowledge.pack_records(pack, 512) is None
    summary = gnb_knowledge.build_pack(pack, FILES, origin="test", moderation=60)
    for name in ("gnb.txt", "chat.jsonl", "heldout.jsonl", "SOURCES.json", "COMPLETE.json"):
        assert (pack / name).exists()
    assert summary["script_functions"] == 3 and summary["chat_train"] > 0
    fitted = gnb_knowledge.pack_records(pack, 128)
    for record in fitted["records"]:
        assert chat_data.conversation_cost(record["messages"]) <= 128

    trees = [{"message_tree_id": f"t{i}", "prompt": {
        "role": "prompter", "text": f"Question number {i}?", "rank": None, "lang": "en", "replies": [
            {"role": "assistant", "text": f"This is the answer to question {i}. It is short.", "rank": 0,
             "lang": "en", "replies": []}]}} for i in range(20)]
    trees_path = tmp_path / "trees.jsonl.gz"
    with gzip.open(trees_path, "wt", encoding="utf-8") as stream:
        for item in trees:
            stream.write(json.dumps(item) + "\n")
    data_dir = tmp_path / "StratagemTraining" / "chat"
    built = chat_session.ensure_chat_data(data_dir, 512, trees_path)
    assert built["built_now"] and built["gnb_practice"] > 0
    assert built["gnb_chat_sha256"] == summary["chat_sha256"]
    train_text = (data_dir / "train.jsonl").read_text() + (data_dir / "validation.jsonl").read_text()
    heldout = [json.loads(line) for line in (pack / "heldout.jsonl").read_text().splitlines()]
    for record in heldout:
        assert json.dumps(record["messages"][0]["content"])[1:-1] not in train_text
    assert chat_session.ensure_chat_data(data_dir, 512, trees_path)["built_now"] is False
    dataset = SFTDataset(data_dir / "train.jsonl", context_length=512, tokenizer=ByteTokenizer())
    assert len(dataset) == built["train_records"]

    # A changed pack rebuilds the chat data.
    gnb_knowledge.build_pack(pack, FILES, origin="test", moderation=80)
    assert chat_session.ensure_chat_data(data_dir, 512, trees_path)["built_now"] is True


def test_chat_data_without_a_pack_is_unchanged(tmp_path):
    trees_path = tmp_path / "trees.jsonl.gz"
    with gzip.open(trees_path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"message_tree_id": "t", "prompt": {
            "role": "prompter", "text": "Why is the sky blue?", "rank": None, "lang": "en", "replies": [
                {"role": "assistant", "text": "Air scatters blue light more than red light, so the sky looks blue.",
                 "rank": 0, "lang": "en", "replies": []}]}}) + "\n")
    built = chat_session.ensure_chat_data(tmp_path / "chat", 512, trees_path)
    assert "gnb_practice" not in built and built["gnb_chat_sha256"] is None
