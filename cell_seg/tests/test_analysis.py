import numpy as np
import pytest
from matplotlib.figure import Figure

from core.analysis import CSV_COLUMNS, CellAnalyzer


@pytest.fixture
def squares():
    lab = np.zeros((100, 120), np.int32)
    lab[60:80, 10:30] = 7   # 400 px
    lab[10:25, 70:85] = 3   # 225 px
    lab[12:17, 20:25] = 9   # 25 px < min_area
    return lab


def test_areas_and_ids(squares):
    cells = CellAnalyzer().run(squares, 50)
    assert [c.id for c in cells] == [1, 2]
    assert [c.area for c in cells] == [225, 400]  # top-right square is read first


def test_renumber_matches_ids(squares):
    a = CellAnalyzer()
    lab = a.renumber(squares, 50)
    for c in a.run(squares, 50):
        assert lab[int(c.centroid[0]), int(c.centroid[1])] == c.id


def test_summary_and_dataframe(squares):
    a = CellAnalyzer()
    cells = a.run(squares, 50)
    table = a.to_dataframe(cells)
    assert list(table.columns) == CSV_COLUMNS
    assert table["id"].tolist() == [1, 2]
    assert table["area_px"].tolist() == [225, 400]
    assert a.summary(cells) == {
        "count": 2, "mean_area": 312.5, "median_area": 312.5, "std_area": 87.5,
        "area_range": (225, 400), "min_area": 225, "max_area": 400, "sum_area": 625,
    }


def test_empty_summary_and_csv():
    a = CellAnalyzer()
    assert a.summary([]) == {
        "count": 0, "mean_area": 0.0, "median_area": 0.0, "std_area": 0.0,
        "area_range": None, "min_area": None, "max_area": None, "sum_area": 0,
    }
    assert a.to_dataframe([]).to_csv(index=False).splitlines() == [",".join(CSV_COLUMNS)]


def test_histogram_figures(squares):
    a = CellAnalyzer()
    empty = a.histogram([])
    assert isinstance(empty, Figure)
    assert not empty.axes[0].patches and not empty.axes[0].lines
    cells = a.run(squares, 50)
    figure = a.histogram(cells, a.summary(cells))
    assert isinstance(figure, Figure)
    assert "processed px²" in figure.axes[0].get_xlabel()
    assert sum(bar.get_height() for bar in figure.axes[0].patches) == 2
    assert [line.get_xdata()[0] for line in figure.axes[0].lines] == [312.5, 312.5]


def test_empty_labels():
    assert CellAnalyzer().run(np.zeros((30, 30), np.int32), 10) == []


@pytest.mark.parametrize("lab", [np.zeros((10, 10)), np.zeros((2, 10, 10), np.int32),
                                 -np.ones((10, 10), np.int32)])
def test_invalid(lab):
    with pytest.raises(ValueError):
        CellAnalyzer().run(lab, 10)
