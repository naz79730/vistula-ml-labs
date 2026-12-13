import platform
from importlib.metadata import version

print("python", platform.python_version())
for line in open("requirements.txt"):
    name = line.strip().split("==")[0]
    if name:
        print(name, version(name))
