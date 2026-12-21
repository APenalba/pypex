"""Regresiones de LCOM4: accesos a propiedades, pares únicos y un recorrido por método."""

import textwrap

import astroid

from pypex.metrics.cohesion import lcom4 as lcom4_module
from pypex.metrics.cohesion.lcom4 import LCOM4
from pypex.parser.astroid_visitor import AstroidNodeVisitor
from pypex.parser.code_entities import Class, Function
from tests.unit.metrics.test_utils import use_instance_attributes


def _class(source: str, name: str) -> Class:
    tree = astroid.parse(textwrap.dedent(source), module_name="sample")
    module = AstroidNodeVisitor(tree, "").analyze()
    return next(c for c in module.classes if c.name == name)


class TestPropertyConnections:
    def setup_method(self):
        self.metric = LCOM4()

    def test_property_read_connects_to_property_method(self):
        cls = _class(
            """
            class Temperature:
                def __init__(self, celsius):
                    self._celsius = celsius

                @property
                def fahrenheit(self):
                    return self._celsius * 9 / 5 + 32

                def describe(self):
                    return f"{self.fahrenheit} F"
            """,
            "Temperature",
        )
        result = self.metric.calculate_class(cls)
        # describe solo accede a la propiedad: sin la arista quedaba aislado (LCOM4 = 2)
        assert result["lcom4"] == 1.0
        assert result["method_connections"] == 1.0
        assert result["attribute_connections"] == 0.0  # __init__ se excluye del grafo

    def test_property_setter_assignment_connects(self):
        cls = _class(
            """
            class Box:
                @property
                def size(self):
                    return self._size

                @size.setter
                def size(self, value):
                    self._size = value

                def reset(self):
                    self.size = 0
            """,
            "Box",
        )
        assert self.metric.calculate_class(cls)["lcom4"] == 1.0

    def test_bound_method_reference_connects(self):
        cls = _class(
            """
            class Button:
                def handle(self):
                    return 1

                def register(self, bus):
                    bus.subscribe(self.handle)
            """,
            "Button",
        )
        assert self.metric.calculate_class(cls)["lcom4"] == 1.0

    def test_property_name_is_not_a_shared_attribute(self):
        cls = _class(
            """
            class Reader:
                @property
                def value(self):
                    return 1

                def a(self):
                    return self.value

                def b(self):
                    return self.value
            """,
            "Reader",
        )
        result = self.metric.calculate_class(cls)
        assert result["lcom4"] == 1.0
        # a-value y b-value por uso directo; no se cuenta a-b como atributo compartido
        assert result["method_connections"] == 2.0
        assert result["attribute_connections"] == 0.0


class TestUniquePairs:
    def setup_method(self):
        self.metric = LCOM4()

    def test_pair_sharing_several_attributes_counts_once(self):
        cls = _class(
            """
            class Rect:
                def __init__(self, w, h):
                    self.w = w
                    self.h = h

                def area(self):
                    return self.w * self.h

                def perimeter(self):
                    return 2 * (self.w + self.h)
            """,
            "Rect",
        )
        result = self.metric.calculate_class(cls)
        # Solo area y perimeter participan; comparten ambos atributos, un par.
        assert result["attribute_connections"] == 1.0

    def test_duplicate_definitions_do_not_create_self_pairs(self):
        method_a = Function(name="a", parent_class="C")
        use_instance_attributes(method_a, {"x"})
        method_a_alt = Function(name="a", parent_class="C")
        use_instance_attributes(method_a_alt, {"x"})
        method_b = Function(name="b", parent_class="C")
        use_instance_attributes(method_b, {"x"})
        cls = Class(name="C", methods=[method_a, method_a_alt, method_b])
        result = self.metric.calculate_class(cls)
        assert result["attribute_connections"] == 1.0
        assert result["lcom4"] == 1.0


class TestSingleWalkPerMethod:
    def test_each_method_body_is_walked_once(self, monkeypatch):
        cls = _class(
            """
            class C:
                def __init__(self):
                    self.x = 1

                def a(self):
                    return self.x

                def b(self):
                    return self.a()
            """,
            "C",
        )
        walked: list[str] = []
        original = lcom4_module._receiver_attributes_scoped

        def counting(node, receiver):
            walked.append(node.name)
            return original(node, receiver)

        monkeypatch.setattr(lcom4_module, "_receiver_attributes_scoped", counting)
        result = LCOM4().calculate_class(cls)
        assert result["lcom4"] == 1.0
        assert sorted(walked) == ["a", "b"]


def test_documented_example_excludes_constructor_as_hub():
    cls = _class(
        """
        class EjemploClase:
            def __init__(self):
                self.attr1 = 0
                self.attr2 = 0
            def metodo_a(self):
                return self.attr1 * 2
            def metodo_b(self):
                return self.attr1 + 1
            def metodo_c(self):
                return self.attr2 + 1
        """,
        "EjemploClase",
    )
    assert LCOM4().calculate_class(cls)["lcom4"] == 2.0


def test_receiver_scoping_counts_closures_but_not_shadowing_parameters():
    cls = _class(
        """
        class C:
            def first(self):
                ignored = lambda self: self.shadowed
                def also_ignored(self):
                    return self.shadowed
                def closure():
                    return self.shared
                return lambda: self.shared
            def second(this):
                return this.shared
        """,
        "C",
    )
    metric = LCOM4()
    assert metric._extract_accessed_attributes_from_ast(cls.methods[0]) == {"shared"}
    assert metric.calculate_class(cls)["attribute_connections"] == 1.0


def test_classmethod_actual_receiver_and_class_attribute_access():
    cls = _class(
        """
        class C:
            CACHE = {}
            @classmethod
            def first(mcs):
                return mcs.CACHE
            @classmethod
            def second(cls):
                return C.CACHE
        """,
        "C",
    )
    metric = LCOM4()
    assert metric._extract_accessed_attributes_from_ast(cls.methods[0]) == {"CACHE"}
    assert metric._extract_method_name("self.second", cls, cls.methods[0]) is None
    assert metric._extract_method_name("mcs.second", cls, cls.methods[0]) == "second"
    assert metric.calculate_class(cls)["attribute_connections"] == 1.0


def test_nested_closure_inside_varargs_method_is_safe_and_connected():
    cls = _class(
        """
        class C:
            def first(self, *args, **kwargs):
                def inner():
                    return self.shared
                return inner()
            def second(this):
                return this.shared
        """,
        "C",
    )
    result = LCOM4().calculate_class(cls)
    assert result["attribute_connections"] == 1.0
    assert result["lcom4"] == 1.0


def test_nested_parameter_shadowing_self_keeps_class_attribute_access():
    cls = _class(
        """
        class MyClass:
            SHARED = 1
            def first(self):
                def inner(self):
                    return MyClass.SHARED
                return inner(None)
            def second(this):
                return MyClass.SHARED
        """,
        "MyClass",
    )
    metric = LCOM4()
    assert metric._extract_accessed_attributes_from_ast(cls.methods[0]) == {"SHARED"}
    assert metric.calculate_class(cls)["attribute_connections"] == 1.0


class TestProtocolIsInterface:
    def test_protocol_with_generic_parameters(self):
        cls = Class(name="P", base_classes=["typing.Protocol[T]"])
        assert LCOM4._is_interface(cls) is True
