import math


class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.local = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def local():
            self.grad += out.grad
            other.grad += out.grad
        out.local = local
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def local():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.local = local
        return out

    def __pow__(self, n):
        out = Value(self.data ** n, (self,))

        def local():
            self.grad += n * self.data ** (n - 1) * out.grad
        out.local = local
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,))

        def local():
            self.grad += (out.data > 0) * out.grad
        out.local = local
        return out

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        out = Value(s, (self,))

        def local():
            self.grad += s * (1 - s) * out.grad
        out.local = local
        return out

    def log(self):
        out = Value(math.log(self.data), (self,))

        def local():
            self.grad += out.grad / self.data
        out.local = local
        return out

    def backward(self):
        order = []
        seen = set()
        stack = [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                for p in node.parents:
                    stack.append((p, False))
        self.grad = 1.0
        for node in reversed(order):
            node.local()

    __radd__ = __add__
    __rmul__ = __mul__
