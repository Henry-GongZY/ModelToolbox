"""Regression cases with valid ONNX models and equal tensor shapes."""

from onnx import TensorProto, checker, helper

from modeltoolbox.diff_engine import diff_models
from modeltoolbox.onnx_importer import load_onnx_bytes


def value(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [2])


def model(nodes, inputs, outputs):
    graph = helper.make_graph(nodes, "test", inputs, [value(t) for t in outputs])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    checker.check_model(proto)
    return proto.SerializeToString()


def compare(a, b):
    return diff_models(load_onnx_bytes(a, "a"), load_onnx_bytes(b, "b"))


def test_swapped_sub_inputs_and_pure_rename():
    def sub(x, y, reverse=False):
        args = [y, x] if reverse else [x, y]
        return model([helper.make_node("Sub", args, ["z"])], [value(x), value(y)], ["z"])

    base = sub("x", "y")
    renamed = compare(base, sub("left", "right"))
    assert renamed.topology_identical and renamed.summary["unchanged"] == 1
    diff = compare(base, sub("x", "y", True))
    assert not diff.topology_identical
    assert diff.summary["connection_changed"] == 1
    assert diff.summary["edge_added"] == diff.summary["edge_removed"] == 2


def test_intermediate_output_and_output_order():
    def chain(outputs):
        return model([helper.make_node("Relu", ["x"], ["h"]),
                      helper.make_node("Neg", ["h"], ["z"])], [value("x")], outputs)

    both = chain(["z", "h"])
    added = compare(chain(["z"]), both)
    assert added.summary["edge_added"] == 1
    assert added.summary["connection_changed"] == 1
    swapped = compare(both, chain(["h", "z"]))
    assert not swapped.topology_identical
    assert swapped.summary["connection_changed"] == 2


def test_recursive_if_structure_and_captures():
    def conditional(op, source, first="x"):
        def branch(kind, tensor, output):
            node = helper.make_node(kind, [tensor], [output])
            return helper.make_graph([node], "branch", [], [value(output)])

        inner = helper.make_node("If", ["cond"], ["inner"],
                                 then_branch=branch(op, source, "yes"),
                                 else_branch=branch("Identity", first, "no"))
        outer = helper.make_node("If", ["cond"], ["z"],
                                 then_branch=helper.make_graph([inner], "nested", [], [value("inner")]),
                                 else_branch=branch("Identity", first, "fallback"))
        cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
        return model([outer], [value(first), value("y"), cond], ["z"])

    base = conditional("Relu", "x")
    for changed in [conditional("Neg", "x"), conditional("Relu", "y")]:
        diff = compare(base, changed)
        assert not diff.topology_identical
        assert diff.summary["attr_changed"] == 1
        assert diff.node_diffs[0].changes[0].field == "attr:then_branch"
    assert compare(base, conditional("Relu", "renamed", "renamed")).topology_identical
