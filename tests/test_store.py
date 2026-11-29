import sys, pathlib, numpy as np, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from recall.store import Store, _unit
from recall.policies import Fifo, Lru, Decay, DecayConsolidate

DIM = 32


def vec(seed, noise=0.0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=DIM)
    if noise:
        v = v / np.linalg.norm(v) + np.random.default_rng(seed + 999).normal(0, noise, DIM)
    return v


def test_capacity_is_never_exceeded():
    st = Store(DIM, 10, Fifo())
    for i in range(50):
        st.write(str(i), vec(i))
    assert len(st) == 10
    assert st.evictions == 40


def test_fifo_drops_the_oldest():
    st = Store(DIM, 3, Fifo())
    for i in range(4):
        st.write(str(i), vec(i))
    assert [it.key for it in st.items] == ["1", "2", "3"]


def test_lru_keeps_what_was_read():
    st = Store(DIM, 3, Lru())
    for i in range(3):
        st.write(str(i), vec(i))
    st.query(vec(0))                 # touch the oldest
    st.write("3", vec(3))
    assert "0" in [it.key for it in st.items]


def test_query_returns_the_nearest():
    st = Store(DIM, 10, Fifo())
    for i in range(10):
        st.write(str(i), vec(i))
    hits = st.query(vec(4), k=1)
    assert hits[0][0].key == "4"


def test_query_on_empty_store():
    assert Store(DIM, 5, Fifo()).query(vec(1)) == []


def test_consolidate_folds_a_near_duplicate():
    st = Store(DIM, 10, DecayConsolidate(threshold=0.9))
    base = _unit(vec(1))
    st.write("a", base)
    st.write("a", base + np.random.default_rng(2).normal(0, 0.01, DIM))
    assert len(st) == 1
    assert st.merges == 1
    assert st.items[0].merged == 2
    assert st.items[0].strength == 2.0


def test_consolidate_leaves_distinct_items_alone():
    st = Store(DIM, 10, DecayConsolidate(threshold=0.9))
    st.write("a", vec(1))
    st.write("b", vec(2))
    assert len(st) == 2
    assert st.merges == 0


def test_decay_prefers_strong_and_recent():
    st = Store(DIM, 2, Decay(tau=5.0))
    st.write("old", vec(1))
    for _ in range(5):
        st.query(vec(1))             # reinforce it
    st.write("mid", vec(2))
    st.write("new", vec(3))
    assert "old" in [it.key for it in st.items]


def test_unit_handles_a_zero_vector():
    z = _unit(np.zeros(DIM))
    assert not np.isnan(z).any()
