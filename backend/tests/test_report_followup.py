from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services.report_agent import ReportAgent, ReportManager


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(ReportManager, "get_report_by_simulation",
                        lambda _: SimpleNamespace(markdown_content="existing report"))
    a = object.__new__(ReportAgent)
    a.simulation_id, a.graph_id, a.simulation_requirement = "sim", "graph", "context"
    a.tools, a.llm, a.zep_tools = {}, Mock(), Mock()
    a.zep_tools.quick_search.return_value.to_text.return_value = "retrieved evidence"
    a.llm.chat.return_value = "answer"
    return a


@pytest.mark.parametrize("question", ["请用图谱核实交接记录", "Please check the knowledge graph for records"])
def test_explicit_lookup(agent, question):
    reply = agent.chat(question, [{"role": "user", "content": "previous"}])
    agent.zep_tools.quick_search.assert_called_once_with(graph_id="graph", query=question, limit=10)
    agent.llm.chat.assert_called_once()
    messages = agent.llm.chat.call_args.kwargs["messages"]
    assert "existing report" in messages[0]["content"]
    assert messages[1]["content"] == "previous"
    assert "retrieved evidence" in messages[-1]["content"]
    assert reply["tool_calls"][0]["name"] == "quick_search"
    assert reply["sources"] == [question]


def test_unavailable_graph_does_not_claim_success(agent):
    agent.zep_tools.quick_search.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        agent.chat("查询图谱中的记录")
    agent.llm.chat.assert_not_called()


def test_report_first_and_optional_tool(agent):
    assert agent.chat("不要检索图谱，仅总结报告")["tool_calls"] == []
    agent.zep_tools.quick_search.assert_not_called()
    agent.llm.chat.side_effect = [
        '<tool_call>{"name":"quick_search","parameters":{"query":"交接"}}</tool_call>', "answer",
    ]
    assert agent.chat("还有记录吗？")["sources"] == ["交接"]
    agent.zep_tools.quick_search.assert_called_once()


@pytest.mark.parametrize("raw", [
    "", "<||DSML||calls>", '<｜｜DSML｜｜ invoke name="quick_search">',
    "<tool_call>{", '<tool_call>{"name":"unknown"}</tool_call>',
    '<tool_call>{"name":"quick_search","parameters":"bad"}</tool_call>',
])
def test_unfinished_tools_not_displayed_or_retried(agent, raw):
    agent.llm.chat.return_value = raw
    with pytest.raises(ValueError):
        agent.chat("再具体一些")
    agent.llm.chat.assert_called_once()
    agent.zep_tools.quick_search.assert_not_called()


def test_last_turn_with_unfinished_tool(agent):
    agent.llm.chat.side_effect = ['{"name":"quick_search","parameters":{"query":"q"}}'] * 2 + ["<｜DSML｜"]
    with pytest.raises(ValueError):
        agent.chat("还知道什么？")
    assert agent.llm.chat.call_count == 3
    assert agent.zep_tools.quick_search.call_count == 2
