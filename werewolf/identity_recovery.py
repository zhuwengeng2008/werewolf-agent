"""Bounded, role-local recovery prefixes; explicit game boundaries only.

This is not a replacement for role memory. Never replay a skill result or a
private chat through the role agent. The HTTP adapter records only successful
deliveries from the current generation while own seat is unknown.
"""
ROLES = frozenset(("wolf","villager","seer","witch"))
STATUSES = frozenset(("night","night_info","discuss","vote","vote_result",
                      "skill_result","wolf_speech","result"))

class RecoveryPrefixes:
    def __init__(self):
        self.reset()

    def reset(self):
        self._rows = {}
        self._seen = {}
        self._overflow = set()
        self._finished = set()

    def start(self, role):
        self._rows.pop(role,None)
        self._seen.pop(role,None)
        self._overflow.discard(role)
        self._finished.discard(role)

    def finished(self,role):
        return role in self._finished

    def record(self, role, status, name, text, day):
        if role not in ROLES or self.finished(role):
            return
        if status == "result":
            self._finished.add(role)
            self._rows.pop(role,None)
            self._seen.pop(role,None)
            self._overflow.discard(role)
            return
        if (role in self._overflow or status not in STATUSES
                or status == "wolf_speech" and role != "wolf"
                or type(day) is not int or not 1 <= day <= 4):
            return
        text = str(text or "")
        if len(text)>4000:
            self._overflow.add(role)
            self._rows.pop(role,None)
            self._seen.pop(role,None)
            return
        row=(status,name,text,day)
        seen=self._seen.setdefault(role,set())
        if row in seen:
            return
        if len(seen)>=128:
            self._overflow.add(role)
            self._rows.pop(role,None)
            self._seen.pop(role,None)
            return
        seen.add(row)
        self._rows.setdefault(role,[]).append(row)

    def snapshot(self,role):
        return tuple(self._rows.get(role,()))

    def incomplete(self,role):
        return role in self._overflow

    def consume(self,role):
        self._rows.pop(role,None)
        self._seen.pop(role,None)
        self._overflow.discard(role)
