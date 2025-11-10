from utils.label.label import Label
from utils.tac.backendinstr import BackendInstr


class AsmCodePrinter:
    INDENTS = "    "
    COMMENT_PROMPT = "#"

    def __init__(self) -> None:
        self.buffer = ""

    def printf(self, fmt: str, **args):
        self.buffer += self.INDENTS + fmt.format(**args)

    def println(self, fmt: str, **args):
        self.buffer += self.INDENTS + fmt.format(**args) + "\n"

    def printLabel(self, label: Label):
        self.buffer += str(label.name) + ":\n"
    # stage 5 
    def printGlobalVar(self, symbol: str, value: int):
        self.buffer += ".globl " + symbol + "\n" + symbol + ":\n" + self.INDENTS + ".word " + str(value) + "\n"

    # stage 5
    def printGlobalArray(self, symbol: str, value: int):
        self.buffer += ".globl " + symbol + "\n" + symbol + ":\n" + self.INDENTS + ".space " + str(value) + "\n"

    # stage 5
    def printGlobalInitArray(self, symbol: str, vals: list[int]):
        self.buffer += ".globl " + symbol + "\n" + symbol + ":\n"
        for val in vals:
            self.buffer += self.INDENTS + ".word " + str(val) + "\n"
            
    def printInstr(self, instr: BackendInstr):
        if instr.isLabel():
            self.buffer += str(instr.label) + ":"
        else:
            self.buffer += self.INDENTS + str(instr)
        self.buffer += "\n"

    def printComment(self, comment: str):
        self.buffer += self.INDENTS + self.COMMENT_PROMPT + " " + comment + "\n"

    def close(self) -> str:
        return self.buffer
