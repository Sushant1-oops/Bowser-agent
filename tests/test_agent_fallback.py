import asyncio
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import config
from app import agent
from app.agent import Agent, guard_key, _click_url_target


class RateLimitError(Exception):
    status_code = 429


def fake_client(fn):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fn)))


def make_agent(clients):
    a = Agent.__new__(Agent)
    a.tools = []
    a._clients = clients
    a._models = [f"model-{i}" for i in range(len(clients))]
    a._client_index = 0
    return a


def test_config_parse_fallbacks():
    parsed = config._parse_fallbacks("a/b@https://x/v1@KEY, c/d@https://y/v1, broken")
    assert parsed == [("a/b", "https://x/v1", "KEY"), ("c/d", "https://y/v1")]


def test_fallback_on_rate_limit_and_sticky():
    calls = []

    async def primary(**kw):
        calls.append("primary")
        raise RateLimitError("429 rate limit exceeded")

    async def backup(**kw):
        calls.append("backup")
        return "ok"

    a = make_agent([fake_client(primary), fake_client(backup)])
    r, model = asyncio.run(a._chat([{"role": "user", "content": "hi"}]))
    assert (r, model) == ("ok", "model-1")
    assert a._client_index == 1
    r2, _ = asyncio.run(a._chat([]))
    assert r2 == "ok" and calls == ["primary", "backup", "backup"]


def test_blocked_after_two_identical_failures():
    calls = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args, retries=1):
            calls.append((tool, args))
            return ("ok", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.allowed = {"browser_click"}
    a.names = {"browser_click"}
    a.browser = FakeBrowser()
    a.emit = _emit
    a.ask_approval = _emit
    hist = [
        {"n": 1, "tool": "browser_click", "args": {"target": "e1"}, "ok": False, "summary": "timeout"},
        {"n": 2, "tool": "browser_click", "args": {"target": "e1"}, "ok": False, "summary": "timeout"},
    ]
    s = {"last_action": {"tool": "browser_click", "args": {"element": "btn", "target": "e1"}},
         "action_history": hist, "iteration_count": 2, "fails": 2,
         "consecutive_same_tool": 2}
    r = asyncio.run(a.act(s))
    assert calls == []
    entry = r["action_history"][-1]
    assert entry["ok"] is False and "BLOCKED" in entry["summary"]
    assert r["fails"] == 2

    s2 = {"last_action": {"tool": "browser_click", "args": {"target": "e3"}},
          "action_history": hist + [{"n": 3, "tool": "browser_click", "args": {"target": "e2"},
                                     "ok": False, "summary": "strict mode"}],
          "iteration_count": 3, "fails": 3,
          "consecutive_same_tool": 3}
    r2 = asyncio.run(a.act(s2))
    assert calls == [("browser_click", {"target": "e3"})]
    assert r2["action_history"][-1]["ok"] is True


def test_guard_key_ignores_irrelevant_kwargs_and_accepts_regex():
    assert guard_key("browser_find", {"text": "Ramayana", "maxResults": 5}) == \
        guard_key("browser_find", {"text": "ramayana"})
    assert guard_key("browser_find", {"regex": "/Ramayana/i"}) == \
        guard_key("browser_find", {"regex": "/ramayana/I"})
    assert guard_key("browser_find", {"text": "a"}) != guard_key("browser_find", {"text": "b"})


def test_guard_key_navigate_normalizes_url():
    """Navigate guard keys should normalize trailing slashes and case."""
    assert guard_key("browser_navigate", {"url": "https://Example.com/"}) == \
        guard_key("browser_navigate", {"url": "https://example.com"})


def test_all_providers_fail():
    async def always_fail(**kw):
        raise RateLimitError("429 rate limit exceeded")

    a = make_agent([fake_client(always_fail), fake_client(always_fail)])
    try:
        asyncio.run(a._chat([]))
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        msg = str(e)
        assert "All 2" in msg and "429" in msg


def test_find_results_channel_carries_refs():
    captured = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args, retries=1):
            if tool == "browser_find":
                return ('- heading "PVR Pacific Mall (The Mall of Faridabad NIT)" [level=2] [ref=f4e2233]\n'
                        '- text: 8766.9 km away\n'
                        '- heading "07:15 AM" [level=5] [ref=f4e233]', [], False)
            return ("ok", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.allowed = {"browser_find", "browser_click"}
    a.names = {"browser_find", "browser_click"}
    a.browser = FakeBrowser()
    a.emit = _emit
    a.ask_approval = _emit
    s = {"last_action": {"tool": "browser_find",
                         "args": {"regex": "heading \"(PVR|INOX)", "maxResults": 100}},
         "action_history": [], "iteration_count": 0, "fails": 0,
         "consecutive_same_tool": 0}
    r = asyncio.run(a.act(s))
    fr = r["find_results"]
    assert "[ref=f4e2233]" in fr and "07:15 AM" in fr
    assert "Find results" in r["action_history"][-1]["summary"]

    a.llm_calls = 0

    async def fake_chat(msgs):
        captured.append(msgs[1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))]), "m"

    a._chat = fake_chat
    d = asyncio.run(a.decide(dict(s, page_snapshot="", user_instruction="t", find_results=fr,
                                  seen_texts={}, current_url="",
                                  plan=["Open the fixtures page and extract the fixtures",
                                        "finish with the fixture list"])))
    assert "Find results from the last browser_find" in captured[0]
    assert "[ref=f4e2233]" in captured[0]
    assert "PLAN —" in captured[0] and "Open the fixtures page" in captured[0]
    assert "Today:" in captured[0]
    assert d["fails"] == 1

    s2 = dict(s, last_action={"tool": "browser_click", "args": {"target": "f4e233"}},
              action_history=r["action_history"], iteration_count=1)
    r2 = asyncio.run(a.act(s2))
    assert r2["find_results"] is None


def test_set_plan_tool_schema():
    fn = agent.SET_PLAN_TOOL["function"]
    assert fn["name"] == "set_plan" and "steps" in fn["parameters"]["properties"]


def test_plan_node_parses_set_plan_and_decide_replans_when_stuck():
    def plan_response():
        args = json.dumps({"steps": ["Open cricinfo fixtures page and extract India fixtures",
                                     "finish with the fixture list"]})
        return SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(
                tool_calls=[SimpleNamespace(function=SimpleNamespace(
                    name="set_plan", arguments=args))]))])

    async def fake_plan_chat(msgs):
        return plan_response(), "m"

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.emit = _emit
    a.llm_calls = 0
    a._chat_planner = fake_plan_chat

    r = asyncio.run(a.plan_node({"user_instruction": "fixtures till 1 jan", "plan": []}))
    assert len(r["plan"]) == 2 and "finish" in r["plan"][-1].lower()

    s = {"user_instruction": "fixtures", "fails": 2, "last_error": "timeout",
         "replans": 0, "iteration_count": 3, "action_history": [],
         "page_snapshot": "x" * 50, "current_url": "https://x.test", "page_text": ""}
    d = asyncio.run(a.decide(s))
    assert d["last_action"] is None and d["replans"] == 1 and len(d["plan"]) == 2

    s2 = dict(s, replans=2)
    captured = []

    async def fake_chat(msgs):
        captured.append(msgs[1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))]), "m"

    a._chat = fake_chat
    d2 = asyncio.run(a.decide(s2))
    assert d2["fails"] == 3 and captured


def test_batch_actions_execute_in_order_and_stop_on_failure():
    calls = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args, retries=1):
            calls.append((tool, dict(args)))
            if tool == "browser_click":
                return ("element not found", [], True)
            return ("ok - Page URL: https://x.test\n- button \"Next\" [ref=e7]", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.allowed = {"browser_navigate", "browser_click", "browser_find"}
    a.names = a.allowed
    a.browser = FakeBrowser()
    a.emit = _emit
    a.ask_approval = _emit
    agent.check_url = lambda u: None

    s = {"last_action": {"tool": "browser_navigate", "args": {"url": "https://x.test"}},
         "pending_actions": [{"tool": "browser_click", "args": {"target": "e7"}},
                             {"tool": "browser_find", "args": {"text": "fixtures"}}],
         "action_history": [], "iteration_count": 0, "fails": 0,
         "consecutive_same_tool": 0}
    r = asyncio.run(a.act(s))
    assert [t for t, _ in calls] == ["browser_navigate", "browser_click"]
    assert r["pending_actions"] == []
    assert r["iteration_count"] == 2 and r["fails"] == 1
    assert len(r["action_history"]) == 2


def test_decide_batches_only_ref_free_trailing_actions():
    def tc(name, args):
        return SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(args)))

    async def fake_chat(msgs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[
            tc("browser_click", {"target": "e5"}),
            tc("browser_find", {"text": "fixtures"}),
            tc("browser_click", {"target": "e9"})]))]), "m"

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.llm_calls = 0
    a.allowed = {"browser_click", "browser_find", "browser_navigate"}
    a.emit = _emit
    a._chat = fake_chat
    s = {"last_action": {"tool": "browser_find", "args": {"text": "x"}},
         "action_history": [{"n": 1, "tool": "browser_find", "args": {"text": "x"},
                             "ok": True, "summary": "ok"}],
         "iteration_count": 1, "fails": 0, "consecutive_same_tool": 0,
         "page_snapshot": "x" * 50, "user_instruction": "t",
         "seen_texts": {}, "current_url": "", "page_text": ""}
    r = asyncio.run(a.decide(s))
    assert r["last_action"]["tool"] == "browser_click"
    assert r["pending_actions"] == [{"tool": "browser_find", "args": {"text": "fixtures"}}]


def test_observe_reuses_snapshot_after_find():
    calls = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args, retries=1):
            calls.append(tool)
            return ("- Page URL: https://x.test/f\n- heading \"Fixtures\" [level=1]", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.names = {"browser_snapshot", "browser_find"}
    a.browser = FakeBrowser()
    a.emit = _emit

    old = "- Page URL: https://x.test/f\n- heading \"Fixtures\" [level=1]\n- text: India v NZ"
    s = {"page_snapshot": old, "page_text": "Fixtures body", "current_url": "https://x.test/f",
         "action_history": [{"n": 1, "tool": "browser_find", "args": {"text": "fixtures"},
                             "ok": True, "summary": "Matched: fixtures"}],
         "seen_texts": {}}
    r = asyncio.run(a.observe(s))
    assert calls == []
    assert r["page_snapshot"] == old
    assert r["current_url"] == "https://x.test/f"
    assert r["seen_texts"]["https://x.test/f"] == "Fixtures body"


def test_third_repeat_navigate_blocked():
    """The 4th visit to the same URL is refused before executing (user's 3-strike design)."""
    calls = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args):
            calls.append((tool, args))
            return ("ok", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.allowed = {"browser_navigate"}
    a.names = {"browser_navigate"}
    a.browser = FakeBrowser()
    a.emit = _emit
    a.ask_approval = _emit
    hist = [{"n": i, "tool": "browser_navigate", "args": {"url": "https://x.test/schedule"},
             "ok": True, "summary": "ok"} for i in (1, 2, 3)]
    s = {"last_action": {"tool": "browser_navigate", "args": {"url": "https://x.test/schedule"}},
         "action_history": hist, "iteration_count": 3, "fails": 0}
    r = asyncio.run(a.act(s))
    assert calls == []
    entry = r["action_history"][-1]
    assert entry["ok"] is False and "BLOCKED" in entry["summary"]
    assert r["fails"] == 0


def test_ref_normalization():
    """Agent should strip common ref prefixes the LLM adds."""
    calls = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args, retries=1):
            calls.append((tool, dict(args)))
            return ("ok", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.allowed = {"browser_click"}
    a.names = {"browser_click"}
    a.browser = FakeBrowser()
    a.emit = _emit
    a.ask_approval = _emit

    s = {"last_action": {"tool": "browser_click", "args": {"target": "ref=e53"}},
         "action_history": [], "iteration_count": 0, "fails": 0,
         "consecutive_same_tool": 0}
    asyncio.run(a.act(s))
    assert calls[-1][1]["target"] == "e53"

    s2 = {"last_action": {"tool": "browser_click", "args": {"element": "e99"}},
          "action_history": [], "iteration_count": 0, "fails": 0,
          "consecutive_same_tool": 0}
    asyncio.run(a.act(s2))
    assert calls[-1][1]["target"] == "e99"


def test_navigate_url_revisit_blocked():
    """Navigating to the same URL 3+ times should be blocked."""
    calls = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args, retries=1):
            calls.append((tool, args))
            return ("ok", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.allowed = {"browser_navigate"}
    a.names = {"browser_navigate"}
    a.browser = FakeBrowser()
    a.emit = _emit
    a.ask_approval = _emit

    hist = [
        {"n": 1, "tool": "browser_navigate", "args": {"url": "https://example.com"}, "ok": True, "summary": "ok"},
        {"n": 2, "tool": "browser_navigate", "args": {"url": "https://example.com"}, "ok": True, "summary": "ok"},
        {"n": 3, "tool": "browser_navigate", "args": {"url": "https://example.com"}, "ok": True, "summary": "ok"},
    ]
    s = {"last_action": {"tool": "browser_navigate", "args": {"url": "https://example.com"}},
         "action_history": hist, "iteration_count": 3, "fails": 0,
         "consecutive_same_tool": 3}
    r = asyncio.run(a.act(s))
    assert r["action_history"][-1]["ok"] is False
    assert "BLOCKED" in r["action_history"][-1]["summary"]


def test_click_url_target_helper():
    """Clean URLs and simple SERP breadcrumbs convert; ambiguous text does not."""
    assert _click_url_target("https://llmgateway.io/timeline") == "https://llmgateway.io/timeline"
    assert _click_url_target("https://llm-stats.com › llm-updates") == "https://llm-stats.com/llm-updates"
    assert _click_url_target("https://x.com › New AI Models — December 2026") is None
    assert _click_url_target("https://x.com › news › ...") is None
    assert _click_url_target("e12") is None
    assert _click_url_target("getByRole('button', { name: 'Submit' })") is None


def test_act_converts_url_click_target_to_navigate():
    """A click whose target is a URL runs as browser_navigate in the same turn."""
    calls = []

    class FakeBrowser:
        tools = []

        async def call(self, tool, args, retries=1):
            calls.append((tool, dict(args)))
            return ("### Ran Playwright code\nawait page.goto('https://llmgateway.io/timeline')", [], False)

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.allowed = {"browser_click", "browser_navigate"}
    a.names = a.allowed
    a.browser = FakeBrowser()
    a.emit = _emit
    a.ask_approval = _emit
    agent.check_url = lambda u: None
    s = {"last_action": {"tool": "browser_click",
                         "args": {"element": "link", "target": "https://llmgateway.io/timeline"}},
         "action_history": [], "iteration_count": 0, "fails": 0,
         "consecutive_same_tool": 0}
    r = asyncio.run(a.act(s))
    assert calls == [("browser_navigate", {"url": "https://llmgateway.io/timeline"})]
    entry = r["action_history"][-1]
    assert entry["tool"] == "browser_navigate" and entry["ok"] is True
    assert "executed as browser_navigate" in entry["summary"]


def test_decide_keeps_last_history_summary_untruncated():
    """The newest action's summary stays full: URLs past char 170 remain visible,
    otherwise the model re-calls info tools (e.g. browser_tabs list loops)."""
    long_url = "https://in.linkedin.com/jobs/view/ai-ml-engineer-at-accenture-in-india-4487549884"
    old_summary = "x" * 200 + "OLDSHOULDBECUT"
    last_summary = "### Result - 0: (current) [Job title | LinkedIn Jobs](" + long_url + ")"
    captured = []

    async def fake_chat(msgs):
        captured.append(msgs[1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))]), "m"

    async def _emit(_e):
        pass

    a = Agent.__new__(Agent)
    a.llm_calls = 0
    a.allowed = {"browser_navigate"}
    a.emit = _emit
    a._chat = fake_chat
    s = {"last_action": {"tool": "browser_tabs", "args": {"action": "list"}},
         "action_history": [
             {"n": 1, "tool": "browser_navigate", "args": {"url": "https://a.test"},
              "ok": True, "summary": old_summary},
             {"n": 2, "tool": "browser_tabs", "args": {"action": "list"},
              "ok": True, "summary": last_summary}],
         "iteration_count": 2, "fails": 0, "consecutive_same_tool": 1,
         "page_snapshot": "", "user_instruction": "t", "find_results": None,
         "seen_texts": {}, "current_url": long_url, "plan": [], "replans": 0,
         "last_error": None, "pending_actions": []}
    asyncio.run(a.decide(s))
    assert long_url in captured[0]
    assert "OLDSHOULDBECUT" not in captured[0]
