from policy import choose


def test_sequential_stop_does_not_see_suffix():
    def observe(a):
        data = {"base": {8: 1.0, 128: 1.0}, "a": {8: 1.04, 128: 1.01}}
        return data[a]

    picks, queried = choose(["a", "unknown"], observe, "stop")
    assert queried == ["a"]
    assert picks == {8: "a", 128: "a"}


def test_single_shape_loss_blocks_early_exit():
    scores = {
        "base": {8: 1.0, 128: 1.0},
        "a": {8: 1.15, 128: 0.95},
        "b": {8: 1.01, 128: 1.10},
    }
    picks, queried = choose(["a", "b"], scores.__getitem__, "stop_shape")
    assert queried == ["a", "b"]
    assert picks == {8: "a", 128: "b"}


def test_keep_control_for_ties():
    for strategy in ["threshold", "shape", "first", "stop_shape", "stop", "all"]:
        picks, _ = choose(["a"], lambda _: {8: 1.0}, strategy)
        assert picks[8] == "base"
