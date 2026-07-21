from realignn.cli.progress import ATTRIBUTION, prepare_graphs, print_banner


class FakeDataset:
    cache = None

    def __init__(self):
        self.graphs = ["a", "b", "c"]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return self.graphs[index]


def test_banner_and_noninteractive_graph_progress(capsys):
    print_banner()
    prepared = prepare_graphs(FakeDataset())
    output = capsys.readouterr().out
    assert "reALIGNN" in output
    assert ATTRIBUTION in output
    assert "Constructing graphs" in output
    assert "3/3" in output
    assert list(prepared) == ["a", "b", "c"]
