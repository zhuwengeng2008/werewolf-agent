"""Keep the SDK's role memory API with independent storage per agent."""

from copy import copy


def isolate_memory(memory):
    # SDK 0.0.4 shares both its default SimpleMemory object and the underlying
    # class dictionary. Assign an instance dictionary on a separate object.
    if hasattr(memory, "memories"):
        memory = copy(memory)
        memory.memories = {}
    return memory
