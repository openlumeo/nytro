from nytro import repo_graph


def test_call_edge_confidence_distinguishes_confirmed_and_possible(tmp_path):
    (tmp_path / "app.py").write_text(
        "class Alpha:\n"
        "    def run(self):\n"
        "        return 1\n\n"
        "class Beta:\n"
        "    def run(self):\n"
        "        return 2\n\n"
        "def exact():\n"
        "    return 42\n\n"
        "def caller(obj):\n"
        "    a = exact()\n"
        "    b = obj.run()\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    graph, _ = repo_graph.build_repo_graph(str(tmp_path))
    call_edges = [e for e in graph.edges if e.relation == "calls" and e.source.endswith("::caller")]
    exact_edges = [e for e in call_edges if e.target.endswith("::exact")]
    assert len(exact_edges) == 1
    assert exact_edges[0].confidence == "confirmed"
    for e in call_edges:
        assert e.confidence in ("confirmed", "possible")
